use core::cmp::Ordering;
use core::fmt;

use arrayvec::ArrayVec;
use num_traits::Zero;
use thiserror::Error;

#[cfg(feature = "alloc")]
use crate::common::shrink_grown_buffer;
#[cfg(feature = "alloc")]
use crate::common::shrink_reserved_buffers;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::common::PARALLEL_SLICE_LENGTH_MISMATCH;
use crate::{FromIteratorLossy, Index, TryFromIterator};

#[cfg(feature = "alloc")]
use super::SparseVecIntoIter;
use super::util::{canonicalize_entries, compact_last_of_runs};

use super::{SparseArrayVecIntoIter, SparseSliceIter};

/// Construct storage from already-canonical `(index, value)` pairs
/// without re-sorting, re-deduplicating, or filtering.
///
/// # Invariants
///
/// The caller MUST guarantee that the iterator yields pairs satisfying
/// all of the following invariants. Violating any of them will produce
/// a silently corrupted storage:
///
/// 1. **Strictly increasing indices**: each index must be strictly
///    greater than the index before it. An equal index or a smaller index
///    corrupts the order, and an index that appears two times gives two
///    entries with the same key.
///
/// The caller SHOULD also guarantee that the iterator yields pairs
/// satisfying the following invariants:
///
/// 1. **No zero values**: every value should be non-zero.
///
/// This is a low-level building block. The sparse arithmetic operators `+`,
/// `-`, `*`, and `mul_add` produce canonical output and build their result
/// through this trait. A storage that does not implement this trait, such as
/// [`SparseSliceStorage`], does not support these operators.
///
/// A storage with a fixed capacity stores the first `N` pairs and discards
/// the pairs that follow. For example, [`SparseArrayVecStorage`] discards
/// every pair after the first `N`. [`TryFromCanonicalPairs`] returns an error
/// in this case.
///
/// The operators find a discarded pair by its count. They count the pairs that
/// the storage takes from the iterator, and they compare this count with the
/// length of the storage. They panic if the length is smaller than the count
/// or if a pair is left in the iterator. For this reason, an implementation
/// must hold every pair that it takes from the iterator, unless the pair does
/// not fit in the capacity. A storage with a fixed capacity can stop taking
/// pairs when it is full, or it can take all pairs and keep only the first
/// ones. The operators detect both cases.
pub trait FromCanonicalPairs<Idx, T>: Sized {
    /// Construct `Self` from guaranteed-canonical `(index, value)` pairs.
    fn from_canonical_pairs(iter: impl IntoIterator<Item = (Idx, T)>) -> Self;
}

/// Checks in a debug build that `indices` is strictly increasing, which is the
/// first invariant of [`FromCanonicalPairs`].
fn debug_assert_strictly_increasing<Idx: Ord>(indices: &[Idx]) {
    debug_assert!(
        indices.windows(2).all(|pair| pair[0] < pair[1]),
        "FromCanonicalPairs requires strictly increasing indices"
    );
}

/// The fallible form of [`FromCanonicalPairs`].
///
/// The caller must give pairs that satisfy the invariants of
/// [`FromCanonicalPairs`]. If the storage cannot hold all pairs, the function
/// returns an error and does not discard pairs without a signal.
///
/// [`SparseVecStorage`] can hold any number of pairs, so its error type is
/// [`Infallible`](core::convert::Infallible). [`SparseArrayVecStorage`] returns
/// [`SparseArrayVecStorageError::StorageExceeded`] if the pairs do not fit in
/// the capacity `N`.
pub trait TryFromCanonicalPairs<Idx, T>: Sized {
    /// The type that the function returns if the storage cannot hold all pairs.
    type Error;

    /// Constructs `Self` from canonical `(index, value)` pairs, or returns an
    /// error if the storage cannot hold all of them.
    ///
    /// # Errors
    ///
    /// For [`SparseArrayVecStorage`], returns
    /// [`SparseArrayVecStorageError::StorageExceeded`] if the iterator yields
    /// more pairs than the capacity `N`. For [`SparseVecStorage`], the error
    /// type is [`Infallible`](core::convert::Infallible), so the function never
    /// returns an error.
    fn try_from_canonical_pairs(
        iter: impl IntoIterator<Item = (Idx, T)>,
    ) -> Result<Self, Self::Error>;
}

/// Makes an empty `Vec` with room for the upper bound of a size hint.
///
/// The operators of this crate pass iterators with a filter. The lower bound
/// of such an iterator is `0`, and a `Vec` that grows from it reallocates
/// many times. The upper bound is the number of input pairs. If the memory
/// manager cannot reserve the upper bound, the function reserves the lower
/// bound only.
#[cfg(feature = "alloc")]
fn vec_for_size_hint<T>(lower: usize, upper: Option<usize>) -> Vec<T> {
    let mut vec = Vec::new();

    if vec.try_reserve_exact(upper.unwrap_or(lower)).is_err() {
        vec.reserve_exact(lower);
    }

    vec
}

/// Backing storage for vector components.
///
/// This trait gives read access to the indices and values. For mutable
/// access, see [`SparseStorageMut`].
///
/// Implemented by the storages for `Vec<Idx>` and `Vec<T>`, for `ArrayVec<Idx, N>`
/// and `ArrayVec<T, N>`, and for `&[Idx]` and `&[T]`.
pub trait SparseStorage<Idx, T> {
    /// The iterator type returned by [`iter`](SparseStorage::iter).
    type Iter<'a>: Iterator<Item = (Idx, T)>
    where
        Self: 'a;
    /// The iterator type returned by [`into_iter`](SparseStorage::into_iter).
    type IntoIter: Iterator<Item = (Idx, T)>;

    /// Returns the number of elements in the storage.
    fn len(&self) -> usize;

    /// Returns true if the storage has a length of 0.
    fn is_empty(&self) -> bool;

    /// Returns a slice containing the entire index storage.
    fn indices(&self) -> &[Idx];

    /// Returns a slice containing the entire value storage.
    fn values(&self) -> &[T];

    /// Returns a borrowing iterator over `(index, value)` pairs.
    fn iter<'a>(&'a self) -> Self::Iter<'a>;

    /// Returns an owning iterator over `(index, value)` pairs.
    fn into_iter(self) -> Self::IntoIter;
}

/// Backing storage for vector components with mutable access to them.
///
/// Implemented for `SparseVecStorage<Idx, T>` and
/// `SparseArrayVecStorage<Idx, T, N>`.
pub trait SparseStorageMut<Idx, T>: SparseStorage<Idx, T> {
    /// Returns a mutable slice containing the entire index storage.
    ///
    /// The indices must stay strictly increasing. A violation is a logic
    /// error: an operation on the storage can then give an incorrect result
    /// or panic, but it does not cause undefined behavior.
    fn indices_mut(&mut self) -> &mut [Idx];

    /// Returns a mutable slice containing the entire value storage.
    fn values_mut(&mut self) -> &mut [T];
}

// MARK: Order Check

/// The reason that an index violates the order of the indices of a storage.
///
/// The error enums of the `Vec` storage and of the `ArrayVec` storage have a
/// variant for each reason, and they implement `From<OrderError<Idx>>`.
#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub(crate) enum OrderError<Idx> {
    /// The index is smaller than the index before it.
    Unsorted(Idx),
    /// The index is equal to the index before it.
    Duplicate(Idx),
}

/// Checks that `index` is larger than the index before it, and then makes
/// `index` the index before the next one.
///
/// If `previous` is `None`, `index` is the first index, and the check passes.
fn check_order<Idx: Ord + Copy>(
    previous: &mut Option<Idx>,
    index: Idx,
) -> Result<(), OrderError<Idx>> {
    if let Some(before) = *previous {
        match index.cmp(&before) {
            Ordering::Greater => {}
            Ordering::Equal => return Err(OrderError::Duplicate(index)),
            Ordering::Less => return Err(OrderError::Unsorted(index)),
        }
    }

    *previous = Some(index);

    Ok(())
}

// MARK: Vec Storage

/// Errors that can occur when constructing a sparse vector from input that is
/// not in strictly increasing order of the indices.
#[cfg(feature = "alloc")]
#[derive(Clone, Eq, PartialEq, Debug, Error)]
pub enum SparseVecStorageError<Idx> {
    /// An index is smaller than the index before it.
    #[error("unsorted sparse-vector keys at index {index}")]
    UnsortedIndices {
        /// The index value of the entry that is smaller than the index before it.
        index: Idx,
    },
    /// An index is equal to the index before it.
    #[error("duplicate sparse-vector key {index}")]
    DuplicateIndices {
        /// The index value that is equal to the index before it.
        index: Idx,
    },
}

#[cfg(feature = "alloc")]
impl<Idx> From<OrderError<Idx>> for SparseVecStorageError<Idx> {
    fn from(error: OrderError<Idx>) -> Self {
        match error {
            OrderError::Unsorted(index) => Self::UnsortedIndices { index },
            OrderError::Duplicate(index) => Self::DuplicateIndices { index },
        }
    }
}

/// Heap-allocated storage for a sparse vector.
///
/// Stores parallel `Vec<Idx>` and `Vec<T>` buffers in a
/// struct-of-arrays layout. Construction from an iterator of
/// `(index, value)` pairs is fallible; see
/// [`SparseVecStorageError`].
#[cfg(feature = "alloc")]
#[derive(Default, Clone, Eq, PartialEq)]
pub struct SparseVecStorage<Idx, T> {
    indices: Vec<Idx>,
    values: Vec<T>,
}

#[cfg(feature = "alloc")]
impl<Idx, T> SparseStorage<Idx, T> for SparseVecStorage<Idx, T>
where
    Idx: Index,
    T: Copy,
{
    type Iter<'a>
        = SparseSliceIter<'a, Idx, T>
    where
        Self: 'a;

    type IntoIter = SparseVecIntoIter<Idx, T>;

    fn len(&self) -> usize {
        self.values.len()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn indices(&self) -> &[Idx] {
        self.indices.as_slice()
    }

    fn values(&self) -> &[T] {
        self.values.as_slice()
    }

    fn iter<'a>(&'a self) -> Self::Iter<'a> {
        SparseSliceIter::new(self.indices.iter(), self.values.iter())
    }

    fn into_iter(self) -> Self::IntoIter {
        SparseVecIntoIter::new(self.indices.into_iter(), self.values.into_iter())
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> SparseStorageMut<Idx, T> for SparseVecStorage<Idx, T>
where
    Idx: Index,
    T: Copy,
{
    fn indices_mut(&mut self) -> &mut [Idx] {
        self.indices.as_mut_slice()
    }

    fn values_mut(&mut self) -> &mut [T] {
        self.values.as_mut_slice()
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> SparseVecStorage<Idx, T> {
    /// Creates the storage from two buffers that hold all entries of the input.
    ///
    /// The buffers must have the same length. The indices must be strictly
    /// increasing. This includes the entries with a zero value, which the
    /// storage does not keep.
    ///
    /// The function removes the entries with a zero value in place, so it does
    /// not copy the entries into new buffers. It then releases the unused
    /// capacity of both buffers.
    ///
    /// # Errors
    ///
    /// Returns [`SparseVecStorageError::UnsortedIndices`] if an index is
    /// smaller than the index before it, and
    /// [`SparseVecStorageError::DuplicateIndices`] if an index is equal to the
    /// index before it.
    #[cfg(feature = "serde")]
    pub(super) fn try_from_buffers(
        mut indices: Vec<Idx>,
        mut values: Vec<T>,
    ) -> Result<Self, SparseVecStorageError<Idx>>
    where
        Idx: Ord + Copy,
        T: Zero,
    {
        debug_assert_eq!(indices.len(), values.len());

        let mut previous = None;
        let mut kept = 0;

        for position in 0..indices.len() {
            check_order(&mut previous, indices[position])?;

            if values[position].is_zero() {
                continue;
            }

            indices.swap(kept, position);
            values.swap(kept, position);
            kept += 1;
        }

        indices.truncate(kept);
        values.truncate(kept);
        shrink_grown_buffer(&mut indices);
        shrink_grown_buffer(&mut values);

        debug_assert_strictly_increasing(&indices);

        Ok(Self { indices, values })
    }

    /// The capacities of the buffers of the indices and of the values.
    #[cfg(all(test, feature = "serde"))]
    pub(super) fn capacities(&self) -> (usize, usize) {
        (self.indices.capacity(), self.values.capacity())
    }
}

/// Constructs a [`SparseVecStorage`] from a sorted, unique iterator.
///
/// The indices of all entries must be strictly increasing. This includes
/// entries with a zero value. The storage does not keep entries with a zero
/// value.
#[cfg(feature = "alloc")]
impl<Idx, T> TryFromIterator<(Idx, T)> for SparseVecStorage<Idx, T>
where
    Idx: Ord + Copy,
    T: Zero,
{
    type Error = SparseVecStorageError<Idx>;

    fn try_from_iter<I>(iter: I) -> Result<Self, Self::Error>
    where
        I: IntoIterator<Item = (Idx, T)>,
    {
        let iter = iter.into_iter();

        // The upper bound of the size hint can be much larger than the number of
        // entries that the storage keeps, for example when the iterator has a
        // filter or when it skips the zero values. Thus only the lower bound is
        // a safe reservation, as in `Vec::from_iter`.
        let (lower, _) = iter.size_hint();
        let mut indices = Vec::with_capacity(lower);
        let mut values = Vec::with_capacity(lower);
        let mut previous: Option<Idx> = None;

        for (index, value) in iter {
            check_order(&mut previous, index)?;

            if !value.is_zero() {
                indices.push(index);
                values.push(value);
            }
        }

        // The reservation counts the entries with a zero value, which the storage
        // does not keep. Release the memory of the unused slots.
        shrink_reserved_buffers(&mut indices, &mut values);

        Ok(Self { indices, values })
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> FromIteratorLossy<(Idx, T)> for SparseVecStorage<Idx, T>
where
    Idx: Ord + Copy,
    T: Zero + PartialEq + Clone,
{
    fn from_iter_lossy<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = (Idx, T)>,
    {
        let iter = iter.into_iter();

        // The upper bound of the size hint is not a safe reservation, because
        // the iterator can have many more items than the storage keeps. The
        // pairs go into the two final buffers at once, so the input with
        // non-decreasing indices needs no other buffer.
        let (lower, _) = iter.size_hint();
        let mut indices: Vec<Idx> = Vec::with_capacity(lower);
        let mut values: Vec<T> = Vec::with_capacity(lower);
        let mut is_sorted = true;

        for (index, value) in iter {
            is_sorted &= indices.last().is_none_or(|last| *last <= index);
            indices.push(index);
            values.push(value);
        }

        if !is_sorted {
            // The sort is stable, so the last pair of an index in the input is
            // the last pair of its run after the sort. The sort needs the
            // pairs in one buffer. The method `drain` keeps the capacity of
            // the two buffers, so they take the sorted pairs back without a
            // new allocation.
            let mut pairs: Vec<(Idx, T)> = indices.drain(..).zip(values.drain(..)).collect();

            pairs.sort_by_key(|pair| pair.0);

            for (index, value) in pairs {
                indices.push(index);
                values.push(value);
            }
        }

        let kept = compact_last_of_runs(&mut indices, &mut values);

        indices.truncate(kept);
        values.truncate(kept);

        shrink_grown_buffer(&mut indices);
        shrink_grown_buffer(&mut values);

        Self { indices, values }
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> FromCanonicalPairs<Idx, T> for SparseVecStorage<Idx, T>
where
    Idx: Ord + Copy,
{
    fn from_canonical_pairs(iter: impl IntoIterator<Item = (Idx, T)>) -> Self {
        let iter = iter.into_iter();
        let (lower, upper) = iter.size_hint();
        let mut indices = vec_for_size_hint(lower, upper);
        let mut values = vec_for_size_hint(lower, upper);

        for (index, value) in iter {
            indices.push(index);
            values.push(value);
        }

        debug_assert_strictly_increasing(&indices);

        // A filter in the iterator makes the upper bound larger than the number
        // of pairs. Release the memory of the unused slots.
        shrink_reserved_buffers(&mut indices, &mut values);

        Self { indices, values }
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> TryFromCanonicalPairs<Idx, T> for SparseVecStorage<Idx, T>
where
    Idx: Ord + Copy,
{
    type Error = core::convert::Infallible;

    fn try_from_canonical_pairs(
        iter: impl IntoIterator<Item = (Idx, T)>,
    ) -> Result<Self, Self::Error> {
        Ok(Self::from_canonical_pairs(iter))
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> fmt::Debug for SparseVecStorage<Idx, T>
where
    Idx: fmt::Debug + Copy + Index,
    T: fmt::Debug + Copy,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

// MARK: ArrayVec Storage

/// Errors that can occur when constructing a sparse vector from input that is
/// not in strictly increasing order of the indices, or that has more entries
/// than the capacity.
#[derive(Clone, Eq, PartialEq, Debug, Error)]
pub enum SparseArrayVecStorageError<Idx> {
    /// An index is smaller than the index before it.
    #[error("unsorted sparse-vector keys at index {index}")]
    UnsortedIndices {
        /// The index value of the entry that is smaller than the index before it.
        index: Idx,
    },
    /// An index is equal to the index before it.
    #[error("duplicate sparse-vector key {index}")]
    DuplicateIndices {
        /// The index value that is equal to the index before it.
        index: Idx,
    },
    /// The iterator yielded more entries than the storage's fixed capacity.
    ///
    /// Entries with a zero value do not use capacity, so they do not count.
    #[error("storage capacity exceeded by at least {excess}")]
    StorageExceeded {
        /// A lower bound of the number of entries that did not fit.
        ///
        /// The constructor stops at the first entry that does not fit. It does
        /// not count the entries after it, so the real number of entries that
        /// did not fit can be larger than `excess`.
        excess: usize,
    },
}

impl<Idx> From<OrderError<Idx>> for SparseArrayVecStorageError<Idx> {
    fn from(error: OrderError<Idx>) -> Self {
        match error {
            OrderError::Unsorted(index) => Self::UnsortedIndices { index },
            OrderError::Duplicate(index) => Self::DuplicateIndices { index },
        }
    }
}

/// Stack-allocated sparse storage with fixed capacity `N`.
///
/// Stores parallel [`ArrayVec<Idx, N>`] and [`ArrayVec<T, N>`]
/// buffers in a struct-of-arrays layout. Construction from an
/// iterator of `(index, value)` pairs is fallible; see
/// [`SparseArrayVecStorageError`].
#[derive(Default, Clone, Eq, PartialEq)]
pub struct SparseArrayVecStorage<Idx, T, const N: usize> {
    indices: ArrayVec<Idx, N>,
    values: ArrayVec<T, N>,
}

impl<Idx, T, const N: usize> SparseStorage<Idx, T> for SparseArrayVecStorage<Idx, T, N>
where
    Idx: Index,
    T: Copy,
{
    type Iter<'a>
        = SparseSliceIter<'a, Idx, T>
    where
        Self: 'a;

    type IntoIter = SparseArrayVecIntoIter<Idx, T, N>;

    fn len(&self) -> usize {
        self.values.len()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn indices(&self) -> &[Idx] {
        self.indices.as_slice()
    }

    fn values(&self) -> &[T] {
        self.values.as_slice()
    }

    fn iter<'a>(&'a self) -> Self::Iter<'a> {
        SparseSliceIter::new(self.indices.iter(), self.values.iter())
    }

    fn into_iter(self) -> Self::IntoIter {
        SparseArrayVecIntoIter::new(self.indices.into_iter(), self.values.into_iter())
    }
}

impl<Idx, T, const N: usize> SparseStorageMut<Idx, T> for SparseArrayVecStorage<Idx, T, N>
where
    Idx: Index,
    T: Copy,
{
    fn indices_mut(&mut self) -> &mut [Idx] {
        self.indices.as_mut_slice()
    }

    fn values_mut(&mut self) -> &mut [T] {
        self.values.as_mut_slice()
    }
}

/// Constructs a [`SparseArrayVecStorage`] from a sorted, unique iterator.
///
/// The indices of all entries must be strictly increasing. This includes
/// entries with a zero value. The storage does not keep entries with a zero
/// value, and they do not use capacity. The other entries must fit in the
/// capacity `N`. If the input has more than one error, the first one in input
/// order selects the returned variant. If one entry is out of order or a
/// duplicate and also does not fit, the result is the error for the order or
/// the duplicate.
impl<Idx, T, const N: usize> TryFromIterator<(Idx, T)> for SparseArrayVecStorage<Idx, T, N>
where
    Idx: Ord + Copy,
    T: Zero,
{
    type Error = SparseArrayVecStorageError<Idx>;

    fn try_from_iter<I>(iter: I) -> Result<Self, Self::Error>
    where
        I: IntoIterator<Item = (Idx, T)>,
    {
        let mut indices = ArrayVec::<Idx, N>::new();
        let mut values = ArrayVec::<T, N>::new();
        let mut previous: Option<Idx> = None;

        for (index, value) in iter {
            check_order(&mut previous, index)?;

            if value.is_zero() {
                continue;
            }

            if indices.is_full() {
                // This entry does not fit. The function does not read the
                // entries after it, so it also ends for an iterator without an end.
                return Err(SparseArrayVecStorageError::StorageExceeded { excess: 1 });
            }

            indices.push(index);
            values.push(value);
        }

        Ok(Self { indices, values })
    }
}

impl<Idx, T, const N: usize> FromIteratorLossy<(Idx, T)> for SparseArrayVecStorage<Idx, T, N>
where
    Idx: Ord + Copy,
    T: Zero + PartialEq + Clone,
{
    /// Constructs the storage from the first `N` pairs of `iter`.
    ///
    /// The pairs after the first `N` are discarded. The last pair of an index
    /// wins, and an index whose last value is zero is removed.
    ///
    /// If the indices of the pairs are non-decreasing, the function works in
    /// place and needs no scratch space. Otherwise it uses
    /// `size_of::<usize>() * N` more bytes of stack.
    fn from_iter_lossy<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = (Idx, T)>,
    {
        let mut indices = ArrayVec::<Idx, N>::new();
        let mut values = ArrayVec::<T, N>::new();
        let mut is_sorted = true;

        for (index, value) in iter.into_iter().take(N) {
            is_sorted &= indices.last().is_none_or(|last| *last <= index);
            indices.push(index);
            values.push(value);
        }

        let len = if is_sorted {
            compact_last_of_runs(indices.as_mut_slice(), values.as_mut_slice())
        } else {
            canonicalize_with_scratch(&mut indices, &mut values)
        };

        indices.truncate(len);
        values.truncate(len);

        Self { indices, values }
    }
}

/// Canonicalizes entries of any order and returns the number of kept entries.
///
/// The array of `N` positions is the scratch space of `canonicalize_entries`.
/// It lives in this function, which the compiler does not inline, so a caller
/// that does not call this function does not reserve stack for the array.
#[inline(never)]
fn canonicalize_with_scratch<Idx, T, const N: usize>(
    indices: &mut ArrayVec<Idx, N>,
    values: &mut ArrayVec<T, N>,
) -> usize
where
    Idx: Ord + Copy,
    T: Zero + PartialEq + Clone,
{
    let mut positions = [0_usize; N];
    let count = indices.len();

    canonicalize_entries(
        indices.as_mut_slice(),
        values.as_mut_slice(),
        &mut positions[..count],
        true,
    )
}

impl<Idx, T, const N: usize> FromCanonicalPairs<Idx, T> for SparseArrayVecStorage<Idx, T, N>
where
    Idx: Ord + Copy,
{
    fn from_canonical_pairs(iter: impl IntoIterator<Item = (Idx, T)>) -> Self {
        let mut indices = ArrayVec::<Idx, N>::new();
        let mut values = ArrayVec::<T, N>::new();
        for (index, value) in iter.into_iter().take(N) {
            indices.push(index);
            values.push(value);
        }

        debug_assert_strictly_increasing(&indices);

        Self { indices, values }
    }
}

impl<Idx, T, const N: usize> TryFromCanonicalPairs<Idx, T> for SparseArrayVecStorage<Idx, T, N>
where
    Idx: Ord + Copy,
{
    type Error = SparseArrayVecStorageError<Idx>;

    /// Returns [`SparseArrayVecStorageError::StorageExceeded`] if the iterator
    /// yields more pairs than the capacity `N`. The field `excess` of the error
    /// is a lower bound of the number of pairs that did not fit.
    fn try_from_canonical_pairs(
        iter: impl IntoIterator<Item = (Idx, T)>,
    ) -> Result<Self, Self::Error> {
        let mut indices = ArrayVec::<Idx, N>::new();
        let mut values = ArrayVec::<T, N>::new();

        for (index, value) in iter {
            if indices.is_full() {
                return Err(SparseArrayVecStorageError::StorageExceeded { excess: 1 });
            }

            indices.push(index);
            values.push(value);
        }

        debug_assert_strictly_increasing(&indices);

        Ok(Self { indices, values })
    }
}

impl<Idx, T, const N: usize> fmt::Debug for SparseArrayVecStorage<Idx, T, N>
where
    Idx: fmt::Debug + Copy + Index,
    T: fmt::Debug + Copy,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

// MARK: Slice Storage

/// Errors that can occur when a [`SparseSlice`](super::SparseSlice) is created
/// from slices with a check.
#[derive(Clone, Eq, PartialEq, Debug, Error)]
pub enum SparseSliceStorageError {
    /// The slice of indices and the slice of values have different lengths.
    #[error(
        "the number of indices ({indices}) is different from the number of values ({values}). \
         Give one index for each value."
    )]
    LengthMismatch {
        /// The length of the slice of indices.
        indices: usize,
        /// The length of the slice of values.
        values: usize,
    },
    /// An index is smaller than the index before it.
    #[error(
        "the index at position {position} is smaller than the index before it. \
         Give the indices in strictly increasing order."
    )]
    UnsortedIndices {
        /// The position of the smaller index in the slice of indices.
        position: usize,
    },
    /// An index is equal to the index before it.
    #[error(
        "the index at position {position} is equal to the index before it. \
         Give each index one time only."
    )]
    DuplicateIndices {
        /// The position of the second occurrence in the slice of indices.
        position: usize,
    },
}

/// Borrowed storage for a sparse vector.
///
/// Wraps a shared slice of indices and a shared slice of values with the same
/// length. The storage gives read access only, and it does not allocate.
#[derive(Default, Copy, Clone, Eq, PartialEq)]
pub struct SparseSliceStorage<'a, Idx, T> {
    indices: &'a [Idx],
    values: &'a [T],
}

impl<'a, Idx, T> SparseSliceStorage<'a, Idx, T> {
    pub(super) fn try_from_slices(
        indices: &'a [Idx],
        values: &'a [T],
    ) -> Result<Self, SparseSliceStorageError>
    where
        Idx: Ord,
    {
        if indices.len() != values.len() {
            return Err(SparseSliceStorageError::LengthMismatch {
                indices: indices.len(),
                values: values.len(),
            });
        }

        for (preceding, pair) in indices.windows(2).enumerate() {
            let position = preceding + 1;

            match pair[1].cmp(&pair[0]) {
                Ordering::Greater => {}
                Ordering::Equal => {
                    return Err(SparseSliceStorageError::DuplicateIndices { position });
                }
                Ordering::Less => {
                    return Err(SparseSliceStorageError::UnsortedIndices { position });
                }
            }
        }

        Ok(Self { indices, values })
    }

    pub(super) const fn from_canonical_slices(indices: &'a [Idx], values: &'a [T]) -> Self {
        assert!(
            indices.len() == values.len(),
            "{}",
            PARALLEL_SLICE_LENGTH_MISMATCH
        );

        Self { indices, values }
    }
}

impl<'a, Idx, T> SparseStorage<Idx, T> for SparseSliceStorage<'a, Idx, T>
where
    Idx: Index,
    T: Copy,
{
    type Iter<'b>
        = SparseSliceIter<'b, Idx, T>
    where
        Self: 'b;

    type IntoIter = SparseSliceIter<'a, Idx, T>;

    fn len(&self) -> usize {
        self.values.len()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn indices(&self) -> &[Idx] {
        self.indices
    }

    fn values(&self) -> &[T] {
        self.values
    }

    fn iter<'b>(&'b self) -> Self::Iter<'b> {
        SparseSliceIter::new(self.indices.iter(), self.values.iter())
    }

    fn into_iter(self) -> Self::IntoIter {
        SparseSliceIter::new(self.indices.iter(), self.values.iter())
    }
}

impl<Idx, T> fmt::Debug for SparseSliceStorage<'_, Idx, T>
where
    Idx: fmt::Debug + Copy + Index,
    T: fmt::Debug + Copy,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(all(test, feature = "std"))]
mod tests;

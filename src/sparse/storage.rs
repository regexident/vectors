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
/// 1. **Strictly increasing indices**, each index must be strictly
///    greater than the previous one. Equality or inversion both
///    corrupt the ordering.
/// 2. **No duplicate indices**, each index must appear at most once.
///    A duplicate effectively merges two entries with the same key
///    into parallel slices, violating the 1:1 correspondence.
///
/// The call SHOULD also guarantee that the iterator yields pairs
/// satisfying the following invariants:
///
/// 1. **No zero values**, every value should be non-zero.
///
/// This is a low-level building block. Higher-level operations
/// (`outer_join`, in-place `Mul`, etc.) produce canonical output and
/// route through this constructor as a fast path.
///
/// A storage with a fixed capacity stores the first `N` pairs and discards
/// the pairs that follow. For example, [`SparseArrayVecStorage`] discards
/// every pair after the first `N`.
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
/// Implemented by the storages for `Vec<T>`, `ArrayVec<T, N>`, and `&[T]`.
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

// MARK: Vec Storage

/// Errors that can occur when constructing a sparse vector from unsorted input.
#[derive(Clone, Eq, PartialEq, Debug, Error)]
pub enum SparseVecStorageError<Idx> {
    /// Indices are not in strictly increasing order; the value at this index was out of order.
    #[error("unsorted sparse-vector keys at index {index}")]
    UnsortedIndices {
        /// The index in the input where the unsorted entry was found.
        index: Idx,
    },
    /// The same index appears more than once; this is the second occurrence.
    #[error("duplicate sparse-vector key {index}")]
    DuplicateIndices {
        /// The index that appears more than once.
        index: Idx,
    },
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
        let mut prev_index: Option<Idx> = None;

        for (index, value) in iter {
            if let Some(prev) = prev_index {
                if index <= prev {
                    return if index == prev {
                        Err(SparseVecStorageError::DuplicateIndices { index })
                    } else {
                        Err(SparseVecStorageError::UnsortedIndices { index })
                    };
                }
            }
            prev_index = Some(index);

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

/// Errors that can occur when constructing a sparse vector from unsorted input.
#[derive(Clone, Eq, PartialEq, Debug, Error)]
pub enum SparseArrayVecStorageError<Idx> {
    /// Indices are not in strictly increasing order; the value at this index was out of order.
    #[error("unsorted sparse-vector keys at index {index}")]
    UnsortedIndices {
        /// The index in the input where the unsorted entry was found.
        index: Idx,
    },
    /// The same index appears more than once; this is the second occurrence.
    #[error("duplicate sparse-vector key {index}")]
    DuplicateIndices {
        /// The index that appears more than once.
        index: Idx,
    },
    /// The iterator yielded more entries than the storage's fixed capacity.
    ///
    /// Entries with a zero value do not use capacity, so they do not count.
    #[error("storage capacity exceeded by {excess}")]
    StorageExceeded {
        /// The number of entries that could not be stored.
        excess: usize,
    },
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
        let mut iter = iter.into_iter();

        let mut indices = ArrayVec::<Idx, N>::new();
        let mut values = ArrayVec::<T, N>::new();
        let mut prev_index: Option<Idx> = None;

        while let Some((index, value)) = iter.next() {
            if let Some(prev) = prev_index {
                if index <= prev {
                    return if index == prev {
                        Err(SparseArrayVecStorageError::DuplicateIndices { index })
                    } else {
                        Err(SparseArrayVecStorageError::UnsortedIndices { index })
                    };
                }
            }
            prev_index = Some(index);

            if value.is_zero() {
                continue;
            }

            if indices.is_full() {
                // This entry and all later non-zero entries do not fit.
                let excess = 1 + iter.filter(|(_, value)| !value.is_zero()).count();

                return Err(SparseArrayVecStorageError::StorageExceeded { excess });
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
mod tests {
    use super::*;
    use crate::TryFromIterator;

    #[test]
    fn vec_unsorted_indices() {
        let err = SparseVecStorage::<u32, f64>::try_from_iter([(2, 1.0), (1, 2.0)]).unwrap_err();
        assert_eq!(err, SparseVecStorageError::UnsortedIndices { index: 1 });
    }

    #[test]
    fn vec_duplicate_indices() {
        let err = SparseVecStorage::<u32, f64>::try_from_iter([(1, 1.0), (1, 2.0)]).unwrap_err();
        assert_eq!(err, SparseVecStorageError::DuplicateIndices { index: 1 });
    }

    #[test]
    fn array_vec_capacity_exceeded() {
        let err =
            SparseArrayVecStorage::<u32, f64, 2>::try_from_iter([(0, 1.0), (1, 2.0), (2, 3.0)])
                .unwrap_err();
        assert_eq!(
            err,
            SparseArrayVecStorageError::StorageExceeded { excess: 1 }
        );
    }

    #[test]
    fn array_vec_unsorted_indices() {
        let err =
            SparseArrayVecStorage::<u32, f64, 3>::try_from_iter([(2, 1.0), (1, 2.0)]).unwrap_err();
        assert_eq!(
            err,
            SparseArrayVecStorageError::UnsortedIndices { index: 1 }
        );
    }

    #[test]
    fn array_vec_duplicate_indices() {
        let err =
            SparseArrayVecStorage::<u32, f64, 3>::try_from_iter([(1, 1.0), (1, 2.0)]).unwrap_err();
        assert_eq!(
            err,
            SparseArrayVecStorageError::DuplicateIndices { index: 1 }
        );
    }

    #[test]
    fn vec_unsorted_indices_with_zero_value() {
        for input in [[(5, 1.0), (3, 0.0)], [(5, 0.0), (3, 1.0)]] {
            let err = SparseVecStorage::<u32, f64>::try_from_iter(input).unwrap_err();

            assert_eq!(err, SparseVecStorageError::UnsortedIndices { index: 3 });
        }
    }

    #[test]
    fn array_vec_unsorted_indices_with_zero_value() {
        for input in [[(5, 1.0), (3, 0.0)], [(5, 0.0), (3, 1.0)]] {
            let err = SparseArrayVecStorage::<u32, f64, 3>::try_from_iter(input).unwrap_err();

            assert_eq!(
                err,
                SparseArrayVecStorageError::UnsortedIndices { index: 3 }
            );
        }
    }

    #[test]
    fn vec_duplicate_indices_with_zero_value() {
        for input in [
            [(3, 0.0), (3, 1.0)],
            [(3, 1.0), (3, 0.0)],
            [(3, 0.0), (3, 0.0)],
        ] {
            let err = SparseVecStorage::<u32, f64>::try_from_iter(input).unwrap_err();

            assert_eq!(err, SparseVecStorageError::DuplicateIndices { index: 3 });
        }
    }

    #[test]
    fn array_vec_duplicate_indices_with_zero_value() {
        for input in [
            [(3, 0.0), (3, 1.0)],
            [(3, 1.0), (3, 0.0)],
            [(3, 0.0), (3, 0.0)],
        ] {
            let err = SparseArrayVecStorage::<u32, f64, 3>::try_from_iter(input).unwrap_err();

            assert_eq!(
                err,
                SparseArrayVecStorageError::DuplicateIndices { index: 3 }
            );
        }
    }

    const SORTED_WITH_ZEROS: [(u32, f64); 6] =
        [(0, 0.0), (1, 0.5), (2, 0.0), (3, -0.0), (4, -2.0), (5, 0.0)];

    #[test]
    fn vec_removes_zero_values() {
        let storage = SparseVecStorage::<u32, f64>::try_from_iter(SORTED_WITH_ZEROS).unwrap();

        assert_eq!(storage.indices(), [1, 4]);
        assert_eq!(storage.values(), [0.5, -2.0]);
    }

    #[test]
    fn array_vec_zero_values_use_no_capacity() {
        let storage =
            SparseArrayVecStorage::<u32, f64, 2>::try_from_iter(SORTED_WITH_ZEROS).unwrap();

        assert_eq!(storage.indices(), [1, 4]);
        assert_eq!(storage.values(), [0.5, -2.0]);
    }

    #[test]
    fn array_vec_excess_counts_only_non_zero_values() {
        let err = SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([
            (0, 1.0),
            (1, 0.0),
            (2, 2.0),
            (3, 0.0),
            (4, 3.0),
        ])
        .unwrap_err();

        assert_eq!(
            err,
            SparseArrayVecStorageError::StorageExceeded { excess: 2 }
        );
    }

    #[test]
    fn array_vec_exceeded_capacity_before_unsorted_zero_value() {
        let err =
            SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([(1, 1.0), (5, 2.0), (3, 0.0)])
                .unwrap_err();

        assert_eq!(
            err,
            SparseArrayVecStorageError::StorageExceeded { excess: 1 }
        );
    }

    #[test]
    fn array_vec_unsorted_zero_value_before_exceeded_capacity() {
        let err =
            SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([(5, 1.0), (3, 0.0), (7, 2.0)])
                .unwrap_err();

        assert_eq!(
            err,
            SparseArrayVecStorageError::UnsortedIndices { index: 3 }
        );
    }

    #[test]
    fn array_vec_unsorted_entry_that_does_not_fit() {
        let err =
            SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([(5, 1.0), (3, 2.0)]).unwrap_err();

        assert_eq!(
            err,
            SparseArrayVecStorageError::UnsortedIndices { index: 3 }
        );
    }

    #[test]
    fn array_vec_duplicate_entry_that_does_not_fit() {
        let err =
            SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([(5, 1.0), (5, 2.0)]).unwrap_err();

        assert_eq!(
            err,
            SparseArrayVecStorageError::DuplicateIndices { index: 5 }
        );
    }

    fn change_one_index_and_one_value<S>(storage: &mut S)
    where
        S: SparseStorageMut<usize, f64>,
    {
        storage.indices_mut()[1] = 5;
        storage.values_mut()[2] = 4.0;
    }

    #[test]
    fn vec_mutable_slices_change_entries() {
        let mut storage =
            SparseVecStorage::<usize, f64>::try_from_iter([(1, 0.5), (3, 2.0), (7, -1.0)]).unwrap();

        change_one_index_and_one_value(&mut storage);

        assert_eq!(storage.indices(), [1, 5, 7]);
        assert_eq!(storage.values(), [0.5, 2.0, 4.0]);
    }

    #[test]
    fn array_vec_mutable_slices_change_entries() {
        let mut storage =
            SparseArrayVecStorage::<usize, f64, 4>::try_from_iter([(1, 0.5), (3, 2.0), (7, -1.0)])
                .unwrap();

        change_one_index_and_one_value(&mut storage);

        assert_eq!(storage.indices(), [1, 5, 7]);
        assert_eq!(storage.values(), [0.5, 2.0, 4.0]);
    }

    #[test]
    fn vec_try_from_iter_releases_the_slots_of_zero_values() {
        // The size hint of this iterator has the lower bound `1000`, but only
        // every hundredth entry is not zero.
        let entries =
            (0_u32..1000).map(|index| (index, if index % 100 == 0 { 1.0_f32 } else { 0.0 }));
        let storage = SparseVecStorage::<u32, f32>::try_from_iter(entries).unwrap();

        assert_eq!(storage.len(), 10);
        assert!(storage.indices.capacity() < 100);
        assert!(storage.values.capacity() < 100);
    }

    #[test]
    fn vec_try_from_iter_does_not_reserve_the_upper_bound() {
        // The upper bound of the size hint is `usize::MAX`, but the iterator
        // yields three entries.
        let entries = (0_usize..usize::MAX)
            .take_while(|&index| index < 3)
            .map(|index| (index, 1.0_f64));
        let storage = SparseVecStorage::<usize, f64>::try_from_iter(entries).unwrap();

        assert_eq!(storage.indices(), [0, 1, 2]);
        assert_eq!(storage.values(), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn vec_from_canonical_pairs_keeps_no_slack_for_a_filtered_iterator() {
        // The size hint of this iterator is `(0, Some(1000))`.
        let pairs = (0_u32..1000)
            .map(|index| (index, index as f32))
            .filter(|(index, _)| index % 100 == 0);
        let storage = SparseVecStorage::<u32, f32>::from_canonical_pairs(pairs);

        assert_eq!(storage.len(), 10);
        assert!(storage.indices.capacity() < 100);
        assert!(storage.values.capacity() < 100);
    }

    #[test]
    fn vec_from_canonical_pairs_reserves_the_exact_length_of_a_sized_iterator() {
        let storage = SparseVecStorage::<u32, f32>::from_canonical_pairs(
            (0_u32..1000).map(|index| (index, 1.0)),
        );

        assert_eq!(storage.len(), 1000);
        assert_eq!(storage.indices.capacity(), 1000);
        assert_eq!(storage.values.capacity(), 1000);
    }

    #[test]
    fn vec_from_canonical_pairs_accepts_an_unbounded_size_hint() {
        let pairs = (0_usize..usize::MAX)
            .take_while(|&index| index < 3)
            .map(|index| (index, 1.0_f64));
        let storage = SparseVecStorage::<usize, f64>::from_canonical_pairs(pairs);

        assert_eq!(storage.indices(), [0, 1, 2]);
    }

    #[test]
    fn vec_try_from_canonical_pairs_keeps_all_pairs() {
        let storage =
            SparseVecStorage::<u32, f64>::try_from_canonical_pairs([(0, 1.0), (4, 2.0), (9, 3.0)])
                .unwrap();

        assert_eq!(storage.indices(), [0, 4, 9]);
        assert_eq!(storage.values(), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn array_vec_try_from_canonical_pairs_fills_the_capacity() {
        let storage =
            SparseArrayVecStorage::<u32, f64, 2>::try_from_canonical_pairs([(0, 1.0), (4, 2.0)])
                .unwrap();

        assert_eq!(storage.indices(), [0, 4]);
        assert_eq!(storage.values(), [1.0, 2.0]);
    }

    #[test]
    fn array_vec_try_from_canonical_pairs_reports_pairs_that_do_not_fit() {
        let error = SparseArrayVecStorage::<u32, f64, 2>::try_from_canonical_pairs([
            (0, 1.0),
            (4, 2.0),
            (9, 3.0),
            (11, 4.0),
        ])
        .unwrap_err();

        assert_eq!(
            error,
            SparseArrayVecStorageError::StorageExceeded { excess: 1 }
        );
    }

    #[test]
    fn vec_from_iter_lossy_keeps_the_last_value_of_each_index() {
        let storage = SparseVecStorage::<u32, i32>::from_iter_lossy([
            (4, 40),
            (2, 20),
            (4, 41),
            (2, 21),
            (9, 90),
        ]);

        assert_eq!(storage.indices(), [2, 4, 9]);
        assert_eq!(storage.values(), [21, 41, 90]);
    }

    #[test]
    fn array_vec_from_iter_lossy_keeps_the_last_value_of_each_index() {
        let storage = SparseArrayVecStorage::<u32, i32, 8>::from_iter_lossy([
            (4, 40),
            (2, 20),
            (4, 41),
            (2, 21),
            (9, 90),
        ]);

        assert_eq!(storage.indices(), [2, 4, 9]);
        assert_eq!(storage.values(), [21, 41, 90]);
    }

    #[test]
    fn from_iter_lossy_removes_an_index_with_a_last_zero_value() {
        let vec_storage = SparseVecStorage::<u32, i32>::from_iter_lossy([(3, 5), (1, 7), (3, 0)]);
        let array_storage =
            SparseArrayVecStorage::<u32, i32, 4>::from_iter_lossy([(3, 5), (1, 7), (3, 0)]);

        assert_eq!(vec_storage.indices(), [1]);
        assert_eq!(vec_storage.values(), [7]);
        assert_eq!(array_storage.indices(), [1]);
        assert_eq!(array_storage.values(), [7]);
    }

    #[test]
    fn vec_from_iter_lossy_accepts_sorted_input() {
        let storage = SparseVecStorage::<u32, i32>::from_iter_lossy([(1, 0), (2, 20), (5, 50)]);

        assert_eq!(storage.indices(), [2, 5]);
        assert_eq!(storage.values(), [20, 50]);
    }
}

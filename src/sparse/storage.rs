use core::cmp::Ordering;
use core::fmt;

use arrayvec::ArrayVec;
use num_traits::Zero;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::{FromIteratorLossy, Index, TryFromIterator};

#[cfg(feature = "alloc")]
use super::SparseVecIntoIter;
use super::util::canonicalize_entries;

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
pub trait FromCanonicalPairs<Idx, T>: Sized {
    /// Construct `Self` from guaranteed-canonical `(index, value)` pairs.
    fn from_canonical_pairs(iter: impl IntoIterator<Item = (Idx, T)>) -> Self;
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
/// Implemented by `Vec<T>` and `ArrayVec<T, N>`.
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
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum SparseVecStorageError<Idx> {
    /// Indices are not in strictly increasing order; the value at this index was out of order.
    UnsortedIndices {
        /// The index in the input where the unsorted entry was found.
        index: Idx,
    },
    /// The same index appears more than once; this is the second occurrence.
    DuplicateIndices {
        /// The index that appears more than once.
        index: Idx,
    },
}

impl<Idx: fmt::Display> fmt::Display for SparseVecStorageError<Idx> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsortedIndices { index } => {
                write!(f, "unsorted sparse-vector keys at index {index}")
            }
            Self::DuplicateIndices { index } => {
                write!(f, "duplicate sparse-vector key {index}")
            }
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
        let (lo, hi) = iter.size_hint();
        let cap = hi.unwrap_or(lo);
        let mut indices = Vec::with_capacity(cap);
        let mut values = Vec::with_capacity(cap);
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
        let (mut indices, mut values): (Vec<Idx>, Vec<T>) = iter.into_iter().unzip();
        let len = canonicalize_entries(&mut indices, &mut values, true);
        indices.truncate(len);
        values.truncate(len);
        indices.shrink_to_fit();
        values.shrink_to_fit();
        Self { indices, values }
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> FromCanonicalPairs<Idx, T> for SparseVecStorage<Idx, T>
where
    Idx: Ord + Copy,
{
    fn from_canonical_pairs(iter: impl IntoIterator<Item = (Idx, T)>) -> Self {
        let (indices, values): (Vec<Idx>, Vec<T>) = iter.into_iter().unzip();

        if cfg!(debug_assertions) {
            let mut prev_index: Option<Idx> = None;

            for (index, _) in indices.iter().zip(values.iter()) {
                if let Some(prev) = prev_index {
                    debug_assert!(
                        *index > prev,
                        "FromCanonicalPairs requires strictly increasing indices"
                    );
                }
                prev_index = Some(*index);
            }
        }

        Self { indices, values }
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
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum SparseArrayVecStorageError<Idx> {
    /// Indices are not in strictly increasing order; the value at this index was out of order.
    UnsortedIndices {
        /// The index in the input where the unsorted entry was found.
        index: Idx,
    },
    /// The same index appears more than once; this is the second occurrence.
    DuplicateIndices {
        /// The index that appears more than once.
        index: Idx,
    },
    /// The iterator yielded more items than the storage's fixed capacity.
    StorageExceeded {
        /// The number of items that could not be stored.
        excess: usize,
    },
}

impl<Idx: fmt::Display> fmt::Display for SparseArrayVecStorageError<Idx> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsortedIndices { index } => {
                write!(f, "unsorted sparse-vector keys at index {index}")
            }
            Self::DuplicateIndices { index } => {
                write!(f, "duplicate sparse-vector key {}", index)
            }
            Self::StorageExceeded { excess } => {
                write!(f, "storage capacity exceeded by {}", excess)
            }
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
/// order selects the returned variant. If one entry is out of order and also
/// does not fit, the result is the error for the order.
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

// #[cfg(feature = "alloc")]
impl<Idx, T, const N: usize> FromIteratorLossy<(Idx, T)> for SparseArrayVecStorage<Idx, T, N>
where
    Idx: Ord + Copy,
    T: Zero + PartialEq + Clone,
{
    fn from_iter_lossy<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = (Idx, T)>,
    {
        let mut indices = ArrayVec::<Idx, N>::new();
        let mut values = ArrayVec::<T, N>::new();

        for (index, value) in iter.into_iter().take(N) {
            indices.push(index);
            values.push(value);
        }

        let len = canonicalize_entries(indices.as_mut_slice(), values.as_mut_slice(), true);
        indices.truncate(len);
        values.truncate(len);

        Self { indices, values }
    }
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

        if cfg!(debug_assertions) {
            let mut prev_index: Option<Idx> = None;

            for (index, _) in indices.iter().zip(values.iter()) {
                if let Some(prev) = prev_index {
                    debug_assert!(
                        *index > prev,
                        "FromCanonicalPairs requires strictly increasing indices"
                    );
                }
                prev_index = Some(*index);
            }
        }

        Self { indices, values }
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
#[derive(Clone, Eq, PartialEq, Debug)]
pub enum SparseSliceStorageError {
    /// The slice of indices and the slice of values have different lengths.
    LengthMismatch {
        /// The length of the slice of indices.
        indices: usize,
        /// The length of the slice of values.
        values: usize,
    },
    /// An index is smaller than the index before it.
    UnsortedIndices {
        /// The position of the smaller index in the slice of indices.
        position: usize,
    },
    /// An index is equal to the index before it.
    DuplicateIndices {
        /// The position of the second occurrence in the slice of indices.
        position: usize,
    },
}

impl fmt::Display for SparseSliceStorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { indices, values } => write!(
                f,
                "the number of indices ({indices}) is different from the number of values \
                 ({values}). Give one index for each value."
            ),
            Self::UnsortedIndices { position } => write!(
                f,
                "the index at position {position} is smaller than the index before it. \
                 Give the indices in strictly increasing order."
            ),
            Self::DuplicateIndices { position } => write!(
                f,
                "the index at position {position} is equal to the index before it. \
                 Give each index one time only."
            ),
        }
    }
}

impl core::error::Error for SparseSliceStorageError {}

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
            "parallel slice length mismatch"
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
    fn array_vec_removes_zero_values() {
        let storage =
            SparseArrayVecStorage::<u32, f64, 6>::try_from_iter(SORTED_WITH_ZEROS).unwrap();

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
}

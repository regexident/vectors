//! Sparse vector representations.
//!
//! Sparse vectors store `(index, value)` pairs in the order of their indices.
//! The indices are unique. The components without a pair are zero.
//! `try_from_iter` and `from_iter_lossy` do not store zero values, but a
//! [`SparseSlice`] can contain them.
//!
//! The storage uses a SoA (Struct-of-Arrays) layout: it holds the indices and
//! the values in two parallel buffers. The generic
//! [`GenericSparseVec<Idx, T, S>`](GenericSparseVec) is parameterized by the
//! index type `Idx`, the value type `T`, and the backing storage `S`. The trait
//! [`SparseVector`] gives read access to a sparse vector.
//!
//! ## Type aliases
//!
//! | Alias | Index storage | Value storage | Description |
//! |-------|---------------|---------------|-------------|
//! | `SparseVec<Idx, T>` | `Vec<Idx>` | `Vec<T>` | Heap-allocated |
//! | `SparseArrayVec<Idx, T, const N>` | `ArrayVec<Idx, N>` | `ArrayVec<T, N>` | Stack-allocated, fixed capacity |
//! | `SparseSlice<'a, Idx, T>` | `&'a [Idx]` | `&'a [T]` | Borrowed, read access only |
//!
//! ## Serialized form
//!
//! With the feature `serde`, each sparse vector implements `serde::Serialize`
//! as a structure with the fields `indices` and `values`, which are sequences
//! of equal length. The form does not depend on the storage, so a
//! `SparseSlice` gives the same serialized form as any other storage with the
//! same stored entries.
//!
//! A `SparseVec` and a `SparseArrayVec` implement `serde::Deserialize`. A
//! `SparseSlice` does not, because a borrowed vector cannot own the data of
//! the input. A serialized `SparseSlice` can be read as a `SparseVec`.
//!
//! The deserializer checks the input. It returns an error if the lengths are
//! different, or if the indices are not strictly increasing. These checks
//! include the entries with a zero value. The deserializer removes the
//! entries with a zero value, as `TryFromIterator` does. For a
//! `SparseArrayVec` with the capacity `N`, all entries of the input count
//! toward `N`, including the entries with a zero value. A format without
//! field names, such as `postcard`, is accepted, and the fields of a
//! structure can come in any order.
//!
//! A change to this form is a breaking change.

use std::fmt;
use std::marker::PhantomData;

use crate::FromIteratorLossy;
use crate::Index;
use crate::TryFromIterator;
use crate::Vector;

/// Functions that put `(index, value)` entries in canonical order: sorted by
/// index, one entry for each index, and no zero values.
pub mod util;

mod common;
mod distance;
mod dot;
mod iter;
mod join;
mod ops;
#[cfg(feature = "serde")]
mod serde;
mod storage;

pub(crate) use self::common::galloping_seek;

pub use self::dot::dot_gallop;
#[cfg(feature = "alloc")]
pub use self::iter::SparseVecIntoIter;
pub use self::iter::{SparseArrayVecIntoIter, SparseSliceIter};
pub use self::join::{InnerJoin, Join, OuterJoin, inner_join, outer_join};
pub use self::storage::{
    FromCanonicalPairs, SparseArrayVecStorage, SparseArrayVecStorageError, SparseSliceStorage,
    SparseSliceStorageError, SparseStorage, SparseStorageMut, TryFromCanonicalPairs,
};
#[cfg(feature = "alloc")]
pub use self::storage::{SparseVecStorage, SparseVecStorageError};

/// A vector whose components are stored as explicit `(index, value)`
/// pairs, sorted by index.
///
/// Unlike [`DenseVector`](crate::dense::DenseVector), sparse vectors
/// do not have to store zero components. The index type is generic, allowing
/// compact representations (e.g. `u32` for low-dimensional spaces).
pub trait SparseVector: Vector {
    /// The unsigned integer type used for component indices.
    type Index: Index;

    /// A slice of all stored indices, in increasing order.
    fn indices(&self) -> &[Self::Index];
    /// A slice of all stored values, parallel to [`indices`](SparseVector::indices).
    fn values(&self) -> &[Self::Value];

    /// A borrowing iterator over stored `(index, value)` pairs.
    fn iter<'a>(&'a self) -> impl Iterator<Item = (Self::Index, Self::Value)>
    where
        Self::Index: 'a,
        Self: 'a;

    /// An owning iterator over stored `(index, value)` pairs.
    fn into_iter(self) -> impl Iterator<Item = (Self::Index, Self::Value)>;
}

/// A sparse vector backed by the storage `S`, which holds the indices and the
/// values in two parallel buffers.
#[derive(Default, Copy, Clone, Eq, PartialEq)]
pub struct GenericSparseVec<Idx, T, S> {
    pub(crate) storage: S,
    _phantom: PhantomData<(Idx, T)>,
}

impl<Idx, T, S> From<S> for GenericSparseVec<Idx, T, S> {
    fn from(storage: S) -> Self {
        Self {
            storage,
            _phantom: PhantomData,
        }
    }
}

/// Heap-allocated sparse vector.
#[cfg(feature = "alloc")]
pub type SparseVec<Idx, T> = GenericSparseVec<Idx, T, SparseVecStorage<Idx, T>>;

/// Stack-allocated sparse vector with capacity `N`.
pub type SparseArrayVec<Idx, T, const N: usize> =
    GenericSparseVec<Idx, T, SparseArrayVecStorage<Idx, T, N>>;

/// Borrowed sparse vector with read access only.
///
/// The vector is `Copy` if `Idx` and `T` are `Copy`, and it does not need an
/// allocator. It borrows one slice of indices and one slice of values.
///
/// The vector can contain stored zeros, because it cannot remove them from the
/// borrowed slices. Thus `len` returns the number of stored values, and this
/// number can include zeros. If all values are finite, `dot` and
/// `squared_distance` give the same result with and without stored zeros. `==`
/// compares the stored entries, so a vector with a stored zero is not equal to
/// the vector without it.
pub type SparseSlice<'a, Idx, T> = GenericSparseVec<Idx, T, SparseSliceStorage<'a, Idx, T>>;

impl<'a, Idx, T> SparseSlice<'a, Idx, T> {
    /// Creates a vector from slices, after a check of the input.
    ///
    /// The entry at position `i` has the index `indices[i]` and the value
    /// `values[i]`. The slices must have the same length, and the indices must
    /// be strictly increasing. The values can include zeros, and the vector
    /// keeps them.
    ///
    /// This function does not copy data.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::sparse::{SparseSlice, SparseSliceStorageError, SparseVector};
    ///
    /// let indices: [u32; 2] = [3, 8];
    /// let vector = SparseSlice::try_from_slices(&indices, &[0.5, 2.0]).unwrap();
    /// assert_eq!(vector.indices(), [3, 8]);
    ///
    /// let error = SparseSlice::try_from_slices(&[8_u32, 3], &[0.5, 2.0]).unwrap_err();
    /// assert_eq!(error, SparseSliceStorageError::UnsortedIndices { position: 1 });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`SparseSliceStorageError::LengthMismatch`] if the lengths are
    /// different. If the lengths are equal, this function returns an error for
    /// the first index that is not larger than the index before it:
    ///
    /// - [`SparseSliceStorageError::UnsortedIndices`] if the index is smaller
    /// - [`SparseSliceStorageError::DuplicateIndices`] if the index is equal
    pub fn try_from_slices(
        indices: &'a [Idx],
        values: &'a [T],
    ) -> Result<Self, SparseSliceStorageError>
    where
        Idx: Ord,
    {
        SparseSliceStorage::try_from_slices(indices, values).map(Self::from)
    }

    /// Creates a vector from slices that the caller guarantees to be canonical.
    ///
    /// The entry at position `i` has the index `indices[i]` and the value
    /// `values[i]`. The indices must be strictly increasing.
    ///
    /// This function does not check the order of the indices. An incorrect
    /// order is a logic error: an operation on the vector can then give an
    /// incorrect result or panic, but it does not cause undefined behavior.
    ///
    /// This function does not copy data. It is a `const fn`, so a `static`
    /// item can contain the vector.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::Dot;
    /// use vectors::dense::DenseSlice;
    /// use vectors::sparse::SparseSlice;
    ///
    /// static WEIGHTS: DenseSlice<'static, f32> = DenseSlice::from_slice(&[0.5, -1.0, 2.0]);
    /// static FEATURES: SparseSlice<'static, u32, f32> =
    ///     SparseSlice::from_canonical_slices(&[0, 2], &[1.0, 3.0]);
    ///
    /// assert!((FEATURES.dot(&WEIGHTS) - 6.5).abs() < 1e-6);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `indices` and `values` have different lengths.
    pub const fn from_canonical_slices(indices: &'a [Idx], values: &'a [T]) -> Self {
        Self {
            storage: SparseSliceStorage::from_canonical_slices(indices, values),
            _phantom: PhantomData,
        }
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> SparseSlice<'_, Idx, T>
where
    Idx: Index,
    T: Copy + num_traits::Zero,
{
    /// Copies the entries of `self` that are not zero into a new [`SparseVec`].
    ///
    /// This method requires the feature `alloc`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::sparse::{SparseSlice, SparseVec, SparseVector};
    ///
    /// let slice = SparseSlice::from_canonical_slices(&[1_u32, 4, 6], &[0.5, 0.0, -2.0]);
    /// let vector: SparseVec<u32, f64> = slice.to_vec();
    /// assert_eq!(vector.indices(), [1, 6]);
    /// assert_eq!(vector.values(), [0.5, -2.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// In a build with debug assertions, this method panics if the indices of
    /// the values that are not zero are not strictly increasing. In other
    /// builds, the new vector keeps the incorrect order.
    pub fn to_vec(self) -> SparseVec<Idx, T> {
        let entries = self.storage.iter().filter(|(_, value)| !value.is_zero());

        SparseVec::from(SparseVecStorage::from_canonical_pairs(entries))
    }
}

impl<Idx, T, S> GenericSparseVec<Idx, T, S>
where
    S: SparseStorage<Idx, T>,
{
    /// The number of stored entries in `self`.
    ///
    /// This is not the number of components of the vector, because the
    /// components without an entry are zero. A `SparseSlice` can contain
    /// stored zeros, and `len` includes them.
    #[inline]
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    /// `true` if `self.len() == 0`, otherwise `false`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    /// Borrows the entries of `self` as a [`SparseSlice`].
    ///
    /// This method does not copy data, and it does not check the order of the
    /// indices again.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::sparse::{SparseArrayVec, SparseSlice};
    /// use vectors::{Dot, TryFromIterator};
    ///
    /// static WEIGHTS: SparseSlice<'static, u16, f32> =
    ///     SparseSlice::from_canonical_slices(&[1, 4], &[2.0, 3.0]);
    ///
    /// let query: SparseArrayVec<u16, f32, 2> = SparseArrayVec::try_from_iter([(4, 0.5)]).unwrap();
    /// assert!((query.as_slice().dot(&WEIGHTS) - 1.5).abs() < 1e-6);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the storage of `self` gives different numbers of indices and
    /// values.
    pub fn as_slice(&self) -> SparseSlice<'_, Idx, T> {
        SparseSlice::from_canonical_slices(self.storage.indices(), self.storage.values())
    }
}

// MARK: TryFromIterator

impl<Idx, T, S> TryFromIterator<(Idx, T)> for GenericSparseVec<Idx, T, S>
where
    S: SparseStorage<Idx, T> + TryFromIterator<(Idx, T)>,
{
    type Error = <S as TryFromIterator<(Idx, T)>>::Error;

    fn try_from_iter<I>(iter: I) -> Result<Self, Self::Error>
    where
        I: IntoIterator<Item = (Idx, T)>,
    {
        S::try_from_iter(iter).map(Self::from)
    }
}

// MARK: FromIteratorLossy

impl<Idx, T, S> FromIteratorLossy<(Idx, T)> for GenericSparseVec<Idx, T, S>
where
    S: SparseStorage<Idx, T> + FromIteratorLossy<(Idx, T)>,
{
    fn from_iter_lossy<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = (Idx, T)>,
    {
        S::from_iter_lossy(iter).into()
    }
}

// MARK: Debug

impl<Idx, T, S> fmt::Debug for GenericSparseVec<Idx, T, S>
where
    Idx: fmt::Debug,
    T: fmt::Debug,
    S: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:?}", self.storage)
    }
}

// MARK: Vector

impl<Idx, T, S: SparseStorage<Idx, T>> Vector for GenericSparseVec<Idx, T, S>
where
    T: Copy,
{
    type Value = T;

    fn len(&self) -> usize {
        self.storage.len()
    }

    fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }
}

// MARK: SparseVector

impl<Idx, T, S> SparseVector for GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy,
    S: SparseStorage<Idx, T>,
{
    type Index = Idx;

    /// The underlying indices as a slice.
    fn indices(&self) -> &[Self::Index] {
        self.storage.indices()
    }

    /// The underlying values as a slice.
    fn values(&self) -> &[Self::Value] {
        self.storage.values()
    }

    fn iter<'a>(&'a self) -> impl Iterator<Item = (Self::Index, Self::Value)>
    where
        Self::Index: 'a,
        Self: 'a,
    {
        self.storage.iter()
    }

    fn into_iter(self) -> impl Iterator<Item = (Self::Index, Self::Value)> {
        self.storage.into_iter()
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use crate::dense::DenseSlice;
    use crate::{Distance, Dot};

    use super::*;

    static WEIGHTS: DenseSlice<'static, f32> = DenseSlice::from_slice(&[0.5, -1.0, 2.0, 4.0]);
    static FEATURES: SparseSlice<'static, u16, f32> =
        SparseSlice::from_canonical_slices(&[1, 3], &[2.0, 1.0]);

    #[test]
    fn static_slice_gives_products_with_static_dense_slice() {
        assert_eq!(FEATURES.dot(&WEIGHTS), 2.0);
        assert_eq!(WEIGHTS.dot(&FEATURES), 2.0);
        assert_eq!(WEIGHTS.squared_distance(&FEATURES), 22.25);
    }

    #[test]
    fn slice_reads_borrowed_entries() {
        let indices: [u8; 3] = [1, 4, 9];
        let values = [0.5, 0.0, -2.0];
        let slice = SparseSlice::from_canonical_slices(&indices, &values);
        let expected = [(1, 0.5), (4, 0.0), (9, -2.0)];

        assert!(std::ptr::eq(slice.indices(), &indices[..]));
        assert!(std::ptr::eq(slice.values(), &values[..]));
        assert_eq!(slice.len(), 3);
        assert!(!slice.is_empty());
        assert_eq!(slice.iter().collect::<Vec<_>>(), expected);
        assert_eq!(slice.into_iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn from_canonical_slices_panics_on_more_indices_than_values() {
        let _ = SparseSlice::<u8, f64>::from_canonical_slices(&[1, 4], &[0.5]);
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn from_canonical_slices_panics_on_more_values_than_indices() {
        let _ = SparseSlice::<u8, f64>::from_canonical_slices(&[1], &[0.5, 2.0]);
    }

    #[test]
    fn as_slice_borrows_the_entries_of_a_vec() {
        let vector: SparseVec<u8, f64> = SparseVec::try_from_iter([(1, 0.5), (4, -2.0)]).unwrap();
        let slice = vector.as_slice();

        assert!(std::ptr::eq(slice.indices(), vector.indices()));
        assert!(std::ptr::eq(slice.values(), vector.values()));
    }

    #[test]
    fn as_slice_borrows_the_entries_of_an_array_vec() {
        let vector: SparseArrayVec<u8, f64, 4> =
            SparseArrayVec::try_from_iter([(1, 0.5), (4, -2.0)]).unwrap();
        let slice = vector.as_slice();

        assert!(std::ptr::eq(slice.indices(), vector.indices()));
        assert!(std::ptr::eq(slice.values(), vector.values()));
    }

    #[test]
    fn as_slice_of_a_slice_does_not_check_the_order() {
        let indices: [u8; 2] = [4, 1];
        let values = [0.5, 0.0];
        let vector = SparseSlice::from_canonical_slices(&indices, &values);
        let slice = vector.as_slice();

        assert!(std::ptr::eq(slice.indices(), &indices[..]));
        assert!(std::ptr::eq(slice.values(), &values[..]));
    }

    #[test]
    fn to_vec_copies_the_entries_that_are_not_zero() {
        let slice = SparseSlice::<u8, f64>::from_canonical_slices(
            &[0, 1, 4, 6, 9],
            &[0.0, 0.5, -0.0, -2.0, 0.0],
        );
        let vector: SparseVec<u8, f64> = slice.to_vec();

        assert_eq!(vector.indices(), [1, 6]);
        assert_eq!(vector.values(), [0.5, -2.0]);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "requires strictly increasing indices")]
    fn to_vec_panics_in_a_debug_build_on_an_incorrect_order() {
        let _ = SparseSlice::<u8, f64>::from_canonical_slices(&[4, 1], &[0.5, 2.0]).to_vec();
    }

    #[test]
    fn slice_is_copied_out_of_a_static_item() {
        // A binding by value moves out of the `static`, so the vector is `Copy`.
        let features = FEATURES;
        let copy = features;

        assert_eq!(features.indices(), [1, 3]);
        assert_eq!(copy.values(), [2.0, 1.0]);
    }

    #[test]
    fn default_slice_is_the_empty_vector() {
        let empty: SparseSlice<'static, u16, f32> = SparseSlice::default();

        assert!(empty.is_empty());
        assert_eq!(empty.indices(), [0_u16; 0]);
        assert_eq!(empty.values(), [0.0_f32; 0]);
    }

    #[test]
    fn slices_are_equal_if_their_stored_entries_are_equal() {
        fn equal<V: Eq>(left: &V, right: &V) -> bool {
            left == right
        }

        let slice =
            |indices, values| SparseSlice::<u8, i32>::from_canonical_slices(indices, values);
        let entries = slice(&[1, 4], &[5, 7]);
        let with_extra_stored_zero = slice(&[1, 4, 9], &[5, 7, 0]);

        assert!(equal(&entries, &slice(&[1, 4], &[5, 7])));
        assert!(!equal(&entries, &slice(&[1, 3], &[5, 7])));
        assert!(!equal(&entries, &slice(&[1, 4], &[5, 8])));
        assert!(!equal(&entries, &with_extra_stored_zero));
    }

    #[test]
    fn debug_shows_the_entries_with_stored_zeros() {
        let slice = SparseSlice::<u8, f64>::from_canonical_slices(&[1, 3], &[0.5, 0.0]);

        assert_eq!(format!("{slice:?}"), "[(1, 0.5), (3, 0.0)]");
    }

    #[test]
    fn stored_zeros_count_in_len_but_do_not_change_products() {
        let with_zeros = SparseSlice::<u16, f32>::from_canonical_slices(
            &[0, 1, 3, 5, 9],
            &[0.0, 2.0, 0.0, 4.0, 0.0],
        );
        let without_zeros = SparseSlice::<u16, f32>::from_canonical_slices(&[1, 5], &[2.0, 4.0]);
        let other =
            SparseSlice::<u16, f32>::from_canonical_slices(&[0, 1, 5, 7], &[8.0, 0.5, 0.25, 1.0]);
        let dense = DenseSlice::from_slice(&[1.0, 3.0, 5.0, 7.0, 9.0, 11.0]);

        assert_eq!(with_zeros.len(), 5);
        assert_eq!(without_zeros.len(), 2);

        for slice in [with_zeros, without_zeros] {
            assert_eq!(slice.dot(&other), 2.0);
            assert_eq!(other.dot(&slice), 2.0);
            assert_eq!(slice.squared_distance(&other), 81.3125);
            assert_eq!(other.squared_distance(&slice), 81.3125);
            assert_eq!(slice.dot(&dense), 50.0);
            assert_eq!(dense.dot(&slice), 50.0);
            assert_eq!(dense.squared_distance(&slice), 206.0);
        }
    }

    #[test]
    fn try_from_slices_reports_both_lengths_if_they_differ() {
        let error = SparseSlice::<u8, f64>::try_from_slices(&[1, 4, 9], &[0.5]).unwrap_err();
        assert_eq!(
            error,
            SparseSliceStorageError::LengthMismatch {
                indices: 3,
                values: 1
            }
        );

        let error = SparseSlice::<u8, f64>::try_from_slices(&[], &[0.5, 2.0]).unwrap_err();
        assert_eq!(
            error,
            SparseSliceStorageError::LengthMismatch {
                indices: 0,
                values: 2
            }
        );
    }

    #[test]
    fn try_from_slices_reports_the_lengths_before_an_order_error() {
        let error = SparseSlice::<u8, f64>::try_from_slices(&[5, 3, 7], &[1.0, 2.0]).unwrap_err();
        assert_eq!(
            error,
            SparseSliceStorageError::LengthMismatch {
                indices: 3,
                values: 2
            }
        );

        let error = SparseSlice::<u8, f64>::try_from_slices(&[3, 3], &[1.0, 2.0, 3.0]).unwrap_err();
        assert_eq!(
            error,
            SparseSliceStorageError::LengthMismatch {
                indices: 2,
                values: 3
            }
        );
    }

    #[test]
    fn slice_error_is_cloned_and_compared() {
        let error = SparseSliceStorageError::LengthMismatch {
            indices: 3,
            values: 1,
        };

        assert_eq!(error.clone(), error);
        assert_ne!(
            error,
            SparseSliceStorageError::LengthMismatch {
                indices: 3,
                values: 2
            }
        );
    }

    #[test]
    fn try_from_slices_reports_the_position_of_the_first_unsorted_index() {
        for (indices, position) in [(&[5, 3, 7, 9], 1), (&[1, 5, 3, 3], 2), (&[1, 5, 7, 6], 3)] {
            let error = SparseSlice::<u8, f64>::try_from_slices(indices, &[1.0; 4]).unwrap_err();

            assert_eq!(error, SparseSliceStorageError::UnsortedIndices { position });
        }
    }

    #[test]
    fn try_from_slices_reports_the_position_of_the_second_of_two_equal_indices() {
        for (indices, position) in [(&[3, 3, 7, 9], 1), (&[1, 4, 4, 2], 2), (&[1, 5, 7, 7], 3)] {
            let error = SparseSlice::<u8, f64>::try_from_slices(indices, &[1.0; 4]).unwrap_err();

            assert_eq!(
                error,
                SparseSliceStorageError::DuplicateIndices { position }
            );
        }
    }

    #[test]
    fn slice_error_is_an_error_that_shows_the_problem_and_the_correction() {
        for (error, message) in [
            (
                SparseSliceStorageError::LengthMismatch {
                    indices: 3,
                    values: 1,
                },
                "the number of indices (3) is different from the number of values (1). \
                 Give one index for each value.",
            ),
            (
                SparseSliceStorageError::UnsortedIndices { position: 2 },
                "the index at position 2 is smaller than the index before it. \
                 Give the indices in strictly increasing order.",
            ),
            (
                SparseSliceStorageError::DuplicateIndices { position: 4 },
                "the index at position 4 is equal to the index before it. \
                 Give each index one time only.",
            ),
        ] {
            let error: Box<dyn core::error::Error> = Box::new(error);

            assert_eq!(error.to_string(), message);
        }
    }
}

//! Dense vector representations.
//!
//! Dense vectors store every component from index `0` to `len()-1`.
//! The generic [`GenericDenseVec<T, S>`](GenericDenseVec) is parameterized by
//! the backing storage `S`. The trait [`DenseVector`] gives read access to a
//! dense vector.
//!
//! ## Type aliases
//!
//! | Alias | Storage | Description |
//! |-------|---------|-------------|
//! | `DenseVec<T>` | `Vec<T>` | Heap-allocated |
//! | `DenseArrayVec<T, const N>` | `ArrayVec<T, N>` | Stack-allocated, fixed capacity |
//! | `DenseSlice<'a, T>` | `&'a [T]` | Borrowed, read access only |
//!
//! ## Serialized form
//!
//! With the feature `serde`, each dense vector implements
//! `serde::Serialize` as a sequence of its values, in the order of the
//! components. The form does not depend on the storage, so a `DenseSlice`
//! gives the same serialized form as any other storage with the same values.
//! A serialized dense vector deserializes as a `DenseVec` or a
//! `DenseArrayVec` if the vector has the capacity for it.
//!
//! A change to this form is a breaking change.

use core::fmt;
use std::marker::PhantomData;
use std::ops::Range;

use crate::FromIteratorLossy;
use crate::Index;
use crate::TryFromIterator;
use crate::Vector;

mod add_scaled;
mod distance;
mod dot;
mod iter;
mod ops;
#[cfg(feature = "serde")]
mod serde;
mod storage;

#[cfg(feature = "alloc")]
pub use self::iter::DenseVecIntoIter;
pub use self::iter::{DenseArrayVecIntoIter, DenseSliceIter, Indexed};
pub use self::storage::{
    DenseArrayVecStorage, DenseArrayVecStorageError, DenseSliceStorage, DenseStorage,
    DenseStorageMut,
};
#[cfg(feature = "alloc")]
pub use self::storage::{DenseVecStorage, DenseVecStorageError};

/// A vector whose components are implicitly indexed `0..len`.
///
/// Every position in `0..len` is stored, making dense vectors suitable
/// when most components are non-zero.
pub trait DenseVector: Vector {
    /// Returns the implicit index space as a half-open range `0..len`.
    ///
    /// # Panics
    ///
    /// Panics if `Idx` cannot represent the length of the vector. For example,
    /// a vector with 256 components needs an index type that is larger than
    /// `u8`.
    fn indices<Idx>(&self) -> Range<Idx>
    where
        Idx: Index;
    /// Returns a slice of all vector components in index order.
    fn values(&self) -> &[Self::Value];

    /// A borrowing iterator over `self`.
    ///
    /// The iterator counts the positions in `Idx`, so `Idx` must represent the
    /// length of the vector. See [`Indexed`] for the limit.
    fn iter<'a, Idx>(&'a self) -> impl Iterator<Item = (Idx, Self::Value)>
    where
        Idx: Index + 'a;

    /// An owning iterator over `self`.
    ///
    /// The iterator counts the positions in `Idx`, so `Idx` must represent the
    /// length of the vector. See [`Indexed`] for the limit.
    fn into_iter<Idx>(self) -> impl Iterator<Item = (Idx, Self::Value)>
    where
        Idx: Index;
}

/// A dense vector backed by storage `S`.
#[derive(Default, Copy, Clone, Eq, PartialEq)]
pub struct GenericDenseVec<T, S> {
    pub(crate) storage: S,
    _phantom: PhantomData<T>,
}

impl<T, S> From<S> for GenericDenseVec<T, S> {
    fn from(storage: S) -> Self {
        Self {
            storage,
            _phantom: PhantomData,
        }
    }
}

/// Heap-allocated dense vector.
#[cfg(feature = "alloc")]
pub type DenseVec<T> = GenericDenseVec<T, DenseVecStorage<T>>;

/// Stack-allocated dense vector with capacity `N`.
pub type DenseArrayVec<T, const N: usize> = GenericDenseVec<T, DenseArrayVecStorage<T, N>>;

/// Borrowed dense vector with read access only.
///
/// The vector is `Copy`, and it does not need an allocator.
pub type DenseSlice<'a, T> = GenericDenseVec<T, DenseSliceStorage<'a, T>>;

impl<'a, T> DenseSlice<'a, T> {
    /// Creates a vector that borrows `values` as its components.
    ///
    /// This function does not copy data. It is a `const fn`, so a `static`
    /// item can contain the vector.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::Dot;
    /// use vectors::dense::DenseSlice;
    ///
    /// static WEIGHTS: DenseSlice<'static, f32> = DenseSlice::from_slice(&[0.5, -1.0, 2.0]);
    ///
    /// let query = DenseSlice::from_slice(&[1.0, 0.0, 1.0]);
    /// assert!((WEIGHTS.dot(&query) - 2.5).abs() < 1e-6);
    /// ```
    pub const fn from_slice(values: &'a [T]) -> Self {
        Self {
            storage: DenseSliceStorage::new(values),
            _phantom: PhantomData,
        }
    }
}

#[cfg(feature = "alloc")]
impl<T> DenseSlice<'_, T>
where
    T: Copy,
{
    /// Copies the components of `self` into a new [`DenseVec`].
    ///
    /// This method requires the feature `alloc`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::dense::{DenseSlice, DenseVector};
    ///
    /// let slice = DenseSlice::from_slice(&[0.5, -1.0, 2.0]);
    /// let owned = slice.to_vec();
    ///
    /// assert_eq!(owned.values(), [0.5, -1.0, 2.0]);
    /// ```
    pub fn to_vec(self) -> DenseVec<T> {
        DenseVec::from(DenseVecStorage::from(self.storage.values().to_vec()))
    }
}

#[cfg(feature = "alloc")]
impl<T> DenseVec<T>
where
    T: Clone,
{
    /// Changes the number of components in `self` to `new_len`.
    ///
    /// If `new_len` is larger than the current length, each new component is a
    /// clone of `value`. If `new_len` is smaller, this method removes the last
    /// components. The components that stay keep their values. These are the
    /// semantics of [`Vec::resize`](alloc::vec::Vec::resize).
    ///
    /// This method requires the feature `alloc`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::TryFromIterator;
    /// use vectors::dense::{DenseVec, DenseVector};
    ///
    /// let mut weights: DenseVec<f64> = DenseVec::try_from_iter([0.5, -1.0]).unwrap();
    ///
    /// // A new feature index 3 occurs, so the vector needs 4 components.
    /// weights.resize(4, 0.0);
    /// assert_eq!(weights.values(), [0.5, -1.0, 0.0, 0.0]);
    ///
    /// weights.resize(1, 0.0);
    /// assert_eq!(weights.values(), [0.5]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the new capacity is larger than `isize::MAX` bytes.
    pub fn resize(&mut self, new_len: usize, value: T) {
        self.storage.resize(new_len, value);
    }
}

impl<T, S> GenericDenseVec<T, S>
where
    S: DenseStorage<T>,
{
    /// The number of components in `self`.
    #[inline]
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    /// `true` if `self.len() == 0`, otherwise `false`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    /// Borrows the components of `self` as a [`DenseSlice`].
    ///
    /// This method does not copy data.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::dense::{DenseVec, DenseVector};
    /// use vectors::TryFromIterator;
    ///
    /// let vector: DenseVec<f64> = DenseVec::try_from_iter([0.5, -1.0, 2.0]).unwrap();
    /// let slice = vector.as_slice();
    ///
    /// assert_eq!(slice.values(), [0.5, -1.0, 2.0]);
    /// ```
    pub fn as_slice(&self) -> DenseSlice<'_, T> {
        DenseSlice::from_slice(self.storage.values())
    }
}

// MARK: TryFromIterator

impl<T, S> TryFromIterator<T> for GenericDenseVec<T, S>
where
    S: DenseStorage<T> + TryFromIterator<T>,
{
    type Error = <S as TryFromIterator<T>>::Error;

    fn try_from_iter<I>(iter: I) -> Result<Self, Self::Error>
    where
        I: IntoIterator<Item = T>,
    {
        S::try_from_iter(iter).map(Self::from)
    }
}

// MARK: FromIteratorLossy

impl<T, S> FromIteratorLossy<T> for GenericDenseVec<T, S>
where
    S: DenseStorage<T> + FromIteratorLossy<T>,
{
    fn from_iter_lossy<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        S::from_iter_lossy(iter).into()
    }
}

// MARK: Debug

impl<T, S> fmt::Debug for GenericDenseVec<T, S>
where
    T: fmt::Debug,
    S: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:?}", self.storage)
    }
}

// MARK: Vector trait

impl<T, S: DenseStorage<T>> Vector for GenericDenseVec<T, S>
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

impl<T, S> DenseVector for GenericDenseVec<T, S>
where
    T: Copy,
    S: DenseStorage<T>,
{
    /// The implicit indices as a range.
    fn indices<Idx>(&self) -> Range<Idx>
    where
        Idx: Index,
    {
        let length = self.storage.len();
        let end = Idx::try_from_usize(length).unwrap_or_else(|| {
            panic!(
                "the length {length} of the vector is larger than the largest value of the index type `{}`. \
                 Use an index type that can represent the length.",
                core::any::type_name::<Idx>()
            )
        });

        Idx::zero()..end
    }

    /// The underlying components as a slice.
    fn values(&self) -> &[Self::Value] {
        self.storage.values()
    }

    fn iter<'a, Idx>(&'a self) -> impl Iterator<Item = (Idx, Self::Value)>
    where
        Idx: Index + 'a,
        S: 'a,
    {
        self.storage.iter()
    }

    fn into_iter<Idx>(self) -> impl Iterator<Item = (Idx, Self::Value)>
    where
        Idx: Index,
    {
        self.storage.into_iter()
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use crate::sparse::SparseVec;
    use crate::{Distance, Dot, TryFromIterator};

    use super::*;

    static WEIGHTS: DenseSlice<'static, f32> = DenseSlice::from_slice(&[0.5, -1.0, 2.0]);

    #[test]
    fn static_slice_gives_products_with_another_slice() {
        let query = [1.0, 3.0, 4.0];
        let query = DenseSlice::from_slice(&query);
        // The vector is `Copy`, so this binding by value moves out of the
        // `static` without an error.
        let weights = WEIGHTS;

        assert_eq!(weights.dot(&query), 5.5);
        assert_eq!(query.dot(&weights), 5.5);
        assert_eq!(weights.squared_distance(&query), 20.25);
        assert_eq!(query.squared_distance(&weights), 20.25);
    }

    #[test]
    fn slice_gives_products_with_sparse_vector() {
        let sparse: SparseVec<usize, f32> = SparseVec::try_from_iter([(0, 2.0), (2, 3.0)]).unwrap();

        assert_eq!(WEIGHTS.dot(&sparse), 7.0);
        assert_eq!(sparse.dot(&WEIGHTS), 7.0);
        assert_eq!(WEIGHTS.squared_distance(&sparse), 4.25);
    }

    #[test]
    fn slice_iterates_over_indices_and_values() {
        let values = [0.5, 0.0, -2.0];
        let slice = DenseSlice::from_slice(&values);
        let expected: [(u8, f64); 3] = [(0, 0.5), (1, 0.0), (2, -2.0)];

        assert_eq!(slice.iter::<u8>().collect::<Vec<_>>(), expected);
        assert_eq!(slice.into_iter::<u8>().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn as_slice_borrows_components_of_vec() {
        let vector: DenseVec<f64> = DenseVec::try_from_iter([0.5, 0.0, -2.0]).unwrap();
        let slice = vector.as_slice();

        assert!(std::ptr::eq(slice.values(), vector.values()));
        assert_eq!(slice.values(), [0.5, 0.0, -2.0]);
    }

    #[test]
    fn as_slice_borrows_components_of_array_vec() {
        let vector: DenseArrayVec<f64, 4> = DenseArrayVec::try_from_iter([0.5, 0.0, -2.0]).unwrap();
        let slice = vector.as_slice();

        assert!(std::ptr::eq(slice.values(), vector.values()));
        assert_eq!(slice.values(), [0.5, 0.0, -2.0]);
    }

    #[test]
    fn to_vec_copies_components_in_order() {
        let values = [0.5, 0.0, -2.0];
        let vector: DenseVec<f64> = DenseSlice::from_slice(&values).to_vec();

        assert_eq!(vector.values(), [0.5, 0.0, -2.0]);
    }

    #[test]
    fn resize_to_larger_length_fills_new_components_with_value() {
        let mut vector: DenseVec<f64> = DenseVec::try_from_iter([0.5, 0.0, -2.0]).unwrap();

        vector.resize(5, 7.5);

        assert_eq!(vector.values(), [0.5, 0.0, -2.0, 7.5, 7.5]);
    }

    #[test]
    fn resize_to_smaller_length_removes_last_components() {
        let mut vector: DenseVec<f64> = DenseVec::try_from_iter([0.5, 0.0, -2.0]).unwrap();

        vector.resize(2, 7.5);

        assert_eq!(vector.values(), [0.5, 0.0]);
    }

    #[test]
    fn to_vec_of_empty_slice_is_empty() {
        let values: [f64; 0] = [];
        let vector: DenseVec<f64> = DenseSlice::from_slice(&values).to_vec();

        assert!(vector.is_empty());
    }

    #[test]
    fn indices_gives_the_range_of_the_length() {
        let vector: DenseVec<f32> = DenseVec::try_from_iter([1.0, 2.0, 3.0]).unwrap();

        assert_eq!(vector.indices::<u8>(), 0..3);
        assert_eq!(vector.indices::<usize>(), 0..3);
    }

    #[test]
    fn indices_accepts_the_largest_length_of_the_index_type() {
        let vector: DenseVec<f32> = DenseVec::try_from_iter((0..255).map(|_| 1.0)).unwrap();

        assert_eq!(vector.indices::<u8>(), 0..255);
    }

    #[test]
    #[should_panic(expected = "the length 256 of the vector is larger than the largest value")]
    fn indices_panics_if_the_length_exceeds_the_index_type() {
        let vector: DenseVec<f32> = DenseVec::try_from_iter((0..256).map(|_| 1.0)).unwrap();

        let _ = vector.indices::<u8>();
    }

    #[test]
    #[should_panic(expected = "u16")]
    fn indices_names_the_index_type_in_the_panic_message() {
        let vector: DenseVec<f32> = DenseVec::try_from_iter((0..70_000).map(|_| 1.0)).unwrap();

        let _ = vector.indices::<u16>();
    }
}

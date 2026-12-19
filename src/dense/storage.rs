use core::fmt;

use arrayvec::ArrayVec;
use thiserror::Error;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::{FromIteratorLossy, Index, TryFromIterator};

#[cfg(feature = "alloc")]
use super::DenseVecIntoIter;
use super::{DenseArrayVecIntoIter, DenseSliceIter};

/// Backing storage for dense vectors.
///
/// This trait gives read access to the components. For mutable access, see
/// [`DenseStorageMut`].
///
/// Implemented by the storages for `Vec<T>`, `ArrayVec<T, N>`, and `&[T]`.
pub trait DenseStorage<T>: Sized {
    /// The iterator type returned by [`iter`](DenseStorage::iter).
    type Iter<'a, Idx>: Iterator<Item = (Idx, T)>
    where
        Idx: Index + 'a,
        Self: 'a;
    /// The iterator type returned by [`into_iter`](DenseStorage::into_iter).
    type IntoIter<Idx>: Iterator<Item = (Idx, T)>
    where
        Idx: Index;

    /// Returns the number of elements in the storage.
    fn len(&self) -> usize;

    /// Returns true if the storage has a length of 0.
    fn is_empty(&self) -> bool;

    /// Returns a slice containing the entire value storage.
    fn values(&self) -> &[T];

    /// Returns a borrowing iterator over `(index, value)` pairs.
    fn iter<'a, Idx>(&'a self) -> Self::Iter<'a, Idx>
    where
        Idx: Index + 'a,
        Self: 'a;

    /// Returns an owning iterator over `(index, value)` pairs.
    fn into_iter<Idx>(self) -> Self::IntoIter<Idx>
    where
        Idx: Index;
}

/// Backing storage for dense vectors with mutable access to the components.
///
/// The operators that change a [`GenericDenseVec`](super::GenericDenseVec)
/// in place require this trait.
///
/// Implemented for `DenseVecStorage<T>` and `DenseArrayVecStorage<T, N>`.
pub trait DenseStorageMut<T>: DenseStorage<T> {
    /// Returns a mutable slice containing the entire value storage.
    fn values_mut(&mut self) -> &mut [T];
}

// MARK: Vec Storage

/// Errors that can arise from a `DenseVecStorage`.
///
/// This enum is empty because construction from a `Vec` is always
/// infallible (unlike fixed-capacity storage). It exists so that
/// `DenseVecStorage` satisfies [`TryFromIterator`].
#[cfg(feature = "alloc")]
#[derive(Debug, Error)]
pub enum DenseVecStorageError {}

/// Heap-allocated storage for a dense vector.
///
/// Wraps a [`Vec<T>`] where every element is a component. Construction
/// from an iterator is always infallible.
#[cfg(feature = "alloc")]
#[derive(Default, Clone, Eq, PartialEq)]
pub struct DenseVecStorage<T> {
    values: Vec<T>,
}

#[cfg(feature = "alloc")]
impl<T> DenseVecStorage<T> {
    /// The capacity of the buffer of the components.
    #[cfg(all(test, feature = "serde"))]
    pub(super) fn capacity(&self) -> usize {
        self.values.capacity()
    }
}

#[cfg(feature = "alloc")]
impl<T> DenseVecStorage<T>
where
    T: Clone,
{
    pub(super) fn resize(&mut self, new_len: usize, value: T) {
        self.values.resize(new_len, value);
    }
}

#[cfg(feature = "alloc")]
impl<T> From<Vec<T>> for DenseVecStorage<T> {
    fn from(values: Vec<T>) -> Self {
        Self { values }
    }
}

#[cfg(feature = "alloc")]
impl<T> DenseStorage<T> for DenseVecStorage<T>
where
    T: Copy,
{
    type Iter<'a, Idx>
        = DenseSliceIter<'a, Idx, T>
    where
        Idx: Index + 'a,
        Self: 'a;
    type IntoIter<Idx>
        = DenseVecIntoIter<Idx, T>
    where
        Idx: Index;

    fn len(&self) -> usize {
        self.values.len()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn values(&self) -> &[T] {
        self.values.as_slice()
    }

    fn iter<'a, Idx>(&'a self) -> Self::Iter<'a, Idx>
    where
        Idx: Index + 'a,
        Self: 'a,
    {
        DenseSliceIter::new(self.values.iter())
    }

    fn into_iter<Idx>(self) -> Self::IntoIter<Idx>
    where
        Idx: Index,
    {
        DenseVecIntoIter::new(self.values.into_iter())
    }
}

#[cfg(feature = "alloc")]
impl<T> DenseStorageMut<T> for DenseVecStorage<T>
where
    T: Copy,
{
    fn values_mut(&mut self) -> &mut [T] {
        self.values.as_mut_slice()
    }
}

#[cfg(feature = "alloc")]
impl<T> TryFromIterator<T> for DenseVecStorage<T> {
    type Error = DenseVecStorageError;

    fn try_from_iter<I>(iter: I) -> Result<Self, Self::Error>
    where
        I: IntoIterator<Item = T>,
    {
        let values = Vec::from_iter(iter);

        Ok(Self { values })
    }
}

#[cfg(feature = "alloc")]
impl<T> FromIteratorLossy<T> for DenseVecStorage<T> {
    fn from_iter_lossy<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let values = Vec::from_iter(iter);

        Self { values }
    }
}

#[cfg(feature = "alloc")]
impl<T> fmt::Debug for DenseVecStorage<T>
where
    T: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:?}", self.values)
    }
}

// MARK: ArrayVec Storage

/// Errors that can arise from a [`DenseArrayVecStorage`].
#[derive(Debug, Error)]
pub enum DenseArrayVecStorageError {
    /// The iterator yielded more items than the fixed capacity `N`.
    ///
    /// The constructor stops at the first item that does not fit. It does not
    /// read the rest of the iterator, so it also ends for an iterator that
    /// has no end.
    #[error("storage capacity exceeded by at least {excess}")]
    StorageExceeded {
        /// A lower bound of the number of items that did not fit.
        ///
        /// The constructor stops at the first item that does not fit. It does
        /// not count the items after it, so the real number of items that did
        /// not fit can be larger than `excess`.
        excess: usize,
    },
}

/// Stack-allocated dense storage backed by an [`ArrayVec`] with fixed
/// capacity `N`.
///
/// Construction from an iterator fails ([`DenseArrayVecStorageError::StorageExceeded`]) when the
/// number of elements exceeds `N`.
#[derive(Default, Clone, Eq, PartialEq)]
pub struct DenseArrayVecStorage<T, const N: usize> {
    values: ArrayVec<T, N>,
}

impl<T, const N: usize> From<ArrayVec<T, N>> for DenseArrayVecStorage<T, N> {
    fn from(values: ArrayVec<T, N>) -> Self {
        Self { values }
    }
}

impl<T, const N: usize> DenseStorage<T> for DenseArrayVecStorage<T, N>
where
    T: Copy,
{
    type Iter<'a, Idx>
        = DenseSliceIter<'a, Idx, T>
    where
        Idx: Index + 'a,
        Self: 'a;
    type IntoIter<Idx>
        = DenseArrayVecIntoIter<Idx, T, N>
    where
        Idx: Index;

    fn len(&self) -> usize {
        self.values.len()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn values(&self) -> &[T] {
        self.values.as_slice()
    }

    fn iter<'a, Idx>(&'a self) -> Self::Iter<'a, Idx>
    where
        Idx: Index + 'a,
        Self: 'a,
    {
        DenseSliceIter::new(self.values.iter())
    }

    fn into_iter<Idx>(self) -> Self::IntoIter<Idx>
    where
        Idx: Index,
    {
        DenseArrayVecIntoIter::new(self.values.into_iter())
    }
}

impl<T, const N: usize> DenseStorageMut<T> for DenseArrayVecStorage<T, N>
where
    T: Copy,
{
    fn values_mut(&mut self) -> &mut [T] {
        self.values.as_mut_slice()
    }
}

impl<T, const N: usize> TryFromIterator<T> for DenseArrayVecStorage<T, N> {
    type Error = DenseArrayVecStorageError;

    fn try_from_iter<I>(iter: I) -> Result<Self, Self::Error>
    where
        I: IntoIterator<Item = T>,
    {
        let mut values = ArrayVec::<T, N>::new();

        for item in iter {
            if values.is_full() {
                return Err(DenseArrayVecStorageError::StorageExceeded { excess: 1 });
            }

            values.push(item);
        }

        Ok(Self { values })
    }
}

impl<T, const N: usize> FromIteratorLossy<T> for DenseArrayVecStorage<T, N> {
    fn from_iter_lossy<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let iter = iter.into_iter().take(N);
        let values = ArrayVec::from_iter(iter);
        Self { values }
    }
}

impl<T, const N: usize> fmt::Debug for DenseArrayVecStorage<T, N>
where
    T: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:?}", self.values)
    }
}

// MARK: Slice Storage

/// Borrowed storage for a dense vector.
///
/// Wraps a shared slice where every element is a component. The storage
/// gives read access only, and it does not allocate.
#[derive(Default, Copy, Clone, Eq, PartialEq)]
pub struct DenseSliceStorage<'a, T> {
    values: &'a [T],
}

impl<'a, T> DenseSliceStorage<'a, T> {
    pub(super) const fn new(values: &'a [T]) -> Self {
        Self { values }
    }
}

impl<'a, T> DenseStorage<T> for DenseSliceStorage<'a, T>
where
    T: Copy,
{
    type Iter<'b, Idx>
        = DenseSliceIter<'b, Idx, T>
    where
        Idx: Index + 'b,
        Self: 'b;
    type IntoIter<Idx>
        = DenseSliceIter<'a, Idx, T>
    where
        Idx: Index;

    fn len(&self) -> usize {
        self.values.len()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn values(&self) -> &[T] {
        self.values
    }

    fn iter<'b, Idx>(&'b self) -> Self::Iter<'b, Idx>
    where
        Idx: Index + 'b,
        Self: 'b,
    {
        DenseSliceIter::new(self.values.iter())
    }

    fn into_iter<Idx>(self) -> Self::IntoIter<Idx>
    where
        Idx: Index,
    {
        DenseSliceIter::new(self.values.iter())
    }
}

impl<T> fmt::Debug for DenseSliceStorage<'_, T>
where
    T: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:?}", self.values)
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {

    use super::*;

    #[test]
    fn vec_debug() {
        let storage = DenseVecStorage::from(Vec::from([0.0, 0.25, 0.5, 0.75, 1.0]));
        assert_eq!(format!("{:?}", storage), "[0.0, 0.25, 0.5, 0.75, 1.0]");
    }

    #[test]
    fn array_vec_debug() {
        let storage = DenseArrayVecStorage::from(ArrayVec::from([0.0, 0.25, 0.5, 0.75, 1.0]));
        assert_eq!(format!("{:?}", storage), "[0.0, 0.25, 0.5, 0.75, 1.0]");
    }

    #[test]
    fn slice_debug() {
        let storage = DenseSliceStorage::new(&[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(format!("{:?}", storage), "[0.0, 0.25, 0.5, 0.75, 1.0]");
    }

    #[test]
    fn array_vec_try_from_iter_reports_the_first_item_that_does_not_fit() {
        let error =
            DenseArrayVecStorage::<f32, 2>::try_from_iter([1.0, 2.0, 3.0, 4.0]).unwrap_err();

        assert!(matches!(
            error,
            DenseArrayVecStorageError::StorageExceeded { excess: 1 }
        ));
    }

    #[test]
    fn array_vec_try_from_iter_ends_for_an_iterator_without_an_end() {
        let error =
            DenseArrayVecStorage::<f32, 4>::try_from_iter(core::iter::repeat(1.0)).unwrap_err();

        assert!(matches!(
            error,
            DenseArrayVecStorageError::StorageExceeded { excess: 1 }
        ));
    }
}

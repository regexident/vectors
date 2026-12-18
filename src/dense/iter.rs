use std::{iter::Copied, ops::AddAssign};

use num_traits::{One, Zero};

#[cfg(feature = "alloc")]
use alloc::vec::IntoIter as VecIntoIter;

use crate::Index;

// MARK: Indexed Iterator

/// An iterator that pairs each element from `inner` with a
/// monotonically increasing index starting at `0`.
///
/// This is the building block for all dense iterators in the crate.
///
/// The counter has the type `Idx`, so it must represent the number of
/// components. A vector with more components than `Idx` can represent, for
/// example 256 components with a `u8` index, panics in a debug build when the
/// iteration reaches the first position that does not fit, and wraps to `0` in
/// a release build. Use an index type that can represent the length of the
/// vector.
pub struct Indexed<Idx, I> {
    index: Idx,
    inner: I,
}

impl<Idx, I> From<I> for Indexed<Idx, I>
where
    Idx: Zero,
{
    fn from(inner: I) -> Self {
        Self {
            index: Idx::zero(),
            inner,
        }
    }
}

impl<Idx, I> Iterator for Indexed<Idx, I>
where
    Idx: One + AddAssign + Copy,
    I: Iterator,
{
    type Item = (Idx, <I as Iterator>::Item);

    fn next(&mut self) -> Option<Self::Item> {
        let value = self.inner.next()?;
        let index = self.index;
        self.index += Idx::one();
        Some((index, value))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<Idx, I> ExactSizeIterator for Indexed<Idx, I>
where
    I: ExactSizeIterator,
    Self: Iterator,
{
}

// MARK: Slice Storage

/// An iterator over a dense vector's components and their implicit
/// indices, backed by a slice.
///
/// This is the borrowing iterator of `DenseVecStorage`,
/// `DenseArrayVecStorage` and `DenseSliceStorage`. It is also the owning
/// iterator of [`DenseSliceStorage`](super::DenseSliceStorage), because that
/// storage does not own its components. A custom storage can have a different
/// iterator.
///
/// The iteration counts the positions in `Idx`. See [`Indexed`] for the limit
/// on the length of the vector.
pub struct DenseSliceIter<'a, Idx, T> {
    inner: Indexed<Idx, Copied<core::slice::Iter<'a, T>>>,
}

impl<'a, Idx, T> DenseSliceIter<'a, Idx, T>
where
    Idx: Index,
    T: Copy,
{
    /// Creates a new `DenseSliceIter` from an iterator over slice
    /// references.
    pub fn new(values: core::slice::Iter<'a, T>) -> Self {
        Self {
            inner: Indexed::from(values.copied()),
        }
    }
}

impl<'a, Idx, T> Iterator for DenseSliceIter<'a, Idx, T>
where
    Idx: Index,
    T: Copy,
{
    type Item = (Idx, T);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<'a, Idx, T> ExactSizeIterator for DenseSliceIter<'a, Idx, T>
where
    Idx: Index,
    T: Copy,
{
}

// MARK: Vec Storage

/// An owning iterator over a dense vector's components and their
/// implicit indices, backed by a [`Vec`](alloc::vec::Vec).
///
/// The iteration counts the positions in `Idx`. See [`Indexed`] for the limit
/// on the length of the vector.
#[cfg(feature = "alloc")]
pub struct DenseVecIntoIter<Idx, T> {
    inner: Indexed<Idx, VecIntoIter<T>>,
}

#[cfg(feature = "alloc")]
impl<Idx, T> DenseVecIntoIter<Idx, T>
where
    Idx: Index,
{
    /// Creates a new `DenseVecIntoIter` from a [`Vec`](alloc::vec::Vec) `VecIntoIter`.
    pub fn new(inner: VecIntoIter<T>) -> Self {
        Self {
            inner: Indexed::from(inner),
        }
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> Iterator for DenseVecIntoIter<Idx, T>
where
    Indexed<Idx, VecIntoIter<T>>: Iterator<Item = (Idx, T)>,
{
    type Item = (Idx, T);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

#[cfg(feature = "alloc")]
impl<Idx, T> ExactSizeIterator for DenseVecIntoIter<Idx, T> where
    Indexed<Idx, VecIntoIter<T>>: Iterator<Item = (Idx, T)> + ExactSizeIterator
{
}

// MARK: ArrayVec Storage

/// An owning iterator over a dense vector's components and their
/// implicit indices, backed by an [`ArrayVec`](arrayvec::ArrayVec)
/// with capacity `N`.
///
/// The iteration counts the positions in `Idx`. See [`Indexed`] for the limit
/// on the length of the vector.
pub struct DenseArrayVecIntoIter<Idx, T, const N: usize> {
    inner: Indexed<Idx, arrayvec::IntoIter<T, N>>,
}

impl<Idx, T, const N: usize> DenseArrayVecIntoIter<Idx, T, N>
where
    Idx: Index,
{
    /// Creates a new `DenseArrayVecIntoIter` from an
    /// [`arrayvec::IntoIter`].
    pub fn new(inner: arrayvec::IntoIter<T, N>) -> Self {
        Self {
            inner: Indexed::from(inner),
        }
    }
}

impl<Idx, T, const N: usize> Iterator for DenseArrayVecIntoIter<Idx, T, N>
where
    Idx: Index,
{
    type Item = (Idx, T);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<Idx, T, const N: usize> ExactSizeIterator for DenseArrayVecIntoIter<Idx, T, N> where Idx: Index {}

#[cfg(all(test, feature = "std"))]
mod tests {
    use arrayvec::ArrayVec;

    use super::*;

    #[test]
    fn indexed_iter() {
        let iter = [0.1, 0.2, 0.3, 0.4, 0.5].into_iter();
        let iter = Indexed::from(iter);
        let actual: Vec<(u32, f32)> = iter.collect();
        let expected = vec![(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.4), (4, 0.5)];
        assert_eq!(actual, expected);
    }

    #[test]
    fn slice_iter() {
        let values = [0.1, 0.2, 0.3, 0.4, 0.5];
        let iter = DenseSliceIter::new(values.iter());
        let actual: Vec<(u32, f32)> = iter.collect();
        let expected = vec![(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.4), (4, 0.5)];
        assert_eq!(actual, expected);
    }

    #[test]
    fn vec_into_iter() {
        let values = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let iter = DenseVecIntoIter::new(values.into_iter());
        let actual: Vec<(u32, f32)> = iter.collect();
        let expected = vec![(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.4), (4, 0.5)];
        assert_eq!(actual, expected);
    }

    #[test]
    fn array_vec_into_iter() {
        let values = ArrayVec::from([0.1, 0.2, 0.3, 0.4, 0.5]);
        let iter = DenseArrayVecIntoIter::new(values.into_iter());
        let actual: Vec<(u32, f32)> = iter.collect();
        let expected = vec![(0, 0.1), (1, 0.2), (2, 0.3), (3, 0.4), (4, 0.5)];
        assert_eq!(actual, expected);
    }

    #[test]
    fn indexed_size_hint_is_exact() {
        let iter = Indexed::<u32, _>::from([0.1, 0.2, 0.3].into_iter());
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert_eq!(iter.len(), 3);
    }

    #[test]
    fn slice_iter_size_hint_is_exact() {
        let values = [0.1, 0.2, 0.3];
        let mut iter = DenseSliceIter::<u32, f32>::new(values.iter());
        assert_eq!(iter.size_hint(), (3, Some(3)));
        iter.next();
        assert_eq!(iter.size_hint(), (2, Some(2)));
        assert_eq!(iter.len(), 2);
    }

    #[test]
    fn vec_into_iter_size_hint_is_exact() {
        let mut iter = DenseVecIntoIter::<u32, f32>::new(vec![0.1, 0.2, 0.3].into_iter());
        assert_eq!(iter.size_hint(), (3, Some(3)));
        iter.next();
        assert_eq!(iter.size_hint(), (2, Some(2)));
        assert_eq!(iter.len(), 2);
    }

    #[test]
    fn array_vec_into_iter_size_hint_is_exact() {
        let values = ArrayVec::<f32, 8>::from_iter([0.1, 0.2, 0.3]);
        let mut iter = DenseArrayVecIntoIter::<u32, f32, 8>::new(values.into_iter());
        assert_eq!(iter.size_hint(), (3, Some(3)));
        iter.next();
        assert_eq!(iter.size_hint(), (2, Some(2)));
        assert_eq!(iter.len(), 2);
    }
}

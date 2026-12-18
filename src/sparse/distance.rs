use std::ops::{Add, Mul, Sub};

use num_traits::{Signed, Zero};

use crate::common::squared_distance_mixed;
use crate::dense::{DenseStorage, GenericDenseVec};
use crate::{Distance, Index};

use super::{GenericSparseVec, Join, SparseStorage, outer_join};

impl<Idx, T, S, S2> Distance<GenericSparseVec<Idx, T, S2>> for GenericSparseVec<Idx, T, S>
where
    Idx: Ord + Copy,
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Zero,
    S: SparseStorage<Idx, T>,
    S2: SparseStorage<Idx, T>,
{
    type Output = T;

    fn squared_distance(&self, rhs: &GenericSparseVec<Idx, T, S2>) -> Self::Output {
        outer_join(
            self.storage.indices(),
            self.storage.values(),
            rhs.storage.indices(),
            rhs.storage.values(),
            |_index, join| match join {
                Join::Left(left) => *left * *left,
                Join::Right(right) => *right * *right,
                Join::Both(left, right) => {
                    let delta = *left - *right;

                    delta * delta
                }
            },
        )
        .fold(T::zero(), |sum, (_, square)| sum + square)
    }
}

impl<Idx, T, S, S2> Distance<GenericDenseVec<T, S2>> for GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy + Signed,
    S: SparseStorage<Idx, T>,
    S2: DenseStorage<T>,
{
    type Output = T;

    /// Calculates the squared Euclidean distance between `self` and `rhs`.
    ///
    /// The dense vector `rhs` is zero beyond its length. Thus an entry of
    /// `self` with an index at or beyond the length of `rhs` adds the square of
    /// its value.
    ///
    /// The time depends on the number of stored entries of `self` and on the
    /// length of `rhs`.
    ///
    /// # Panics
    ///
    /// Panics if the storage of `self` gives different numbers of indices and
    /// values.
    fn squared_distance(&self, rhs: &GenericDenseVec<T, S2>) -> Self::Output {
        squared_distance_mixed(
            rhs.storage.values(),
            self.storage.indices(),
            self.storage.values(),
        )
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use crate::TryFromIterator;
    use crate::sparse::SparseVec;

    use super::*;

    use approx::assert_relative_eq;

    type Vector = SparseVec<usize, f32>;

    #[test]
    fn squared_distance_overlapping() {
        let a: Vector = SparseVec::try_from_iter(vec![(0, 1.0), (1, 2.0), (2, 3.0)]).unwrap();
        let b: Vector = SparseVec::try_from_iter(vec![(0, 3.0), (1, 2.0), (2, 1.0)]).unwrap();
        assert_relative_eq!(a.squared_distance(&b), 8.0, epsilon = 0.001);
    }

    #[test]
    fn squared_distance_disjoint() {
        let a: Vector = SparseVec::try_from_iter(vec![(0, 1.0), (1, 2.0)]).unwrap();
        let b: Vector = SparseVec::try_from_iter(vec![(10, 3.0), (11, 4.0)]).unwrap();
        assert_relative_eq!(a.squared_distance(&b), 30.0, epsilon = 0.001);
    }

    #[test]
    fn squared_distance_empty() {
        let a: Vector = SparseVec::try_from_iter(vec![]).unwrap();
        let b: Vector = SparseVec::try_from_iter(vec![(0, 5.0)]).unwrap();
        assert_relative_eq!(a.squared_distance(&b), 25.0, epsilon = 0.001);
    }

    #[test]
    fn squared_distance_both_empty() {
        let a: Vector = SparseVec::try_from_iter(vec![]).unwrap();
        let b: Vector = SparseVec::try_from_iter(vec![]).unwrap();
        assert_relative_eq!(a.squared_distance(&b), 0.0, epsilon = 0.001);
    }
}

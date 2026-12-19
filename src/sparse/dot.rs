use std::ops::{Add, Mul};

use num_traits::{Num, Zero};

use crate::{
    Dot, Index,
    common::{assert_parallel_slices, dot_mixed},
    dense::{DenseStorage, DenseVector, GenericDenseVec},
};

use super::{GenericSparseVec, SparseStorage, SparseVector, galloping_seek};

impl<Idx, T, S, S2> Dot<GenericSparseVec<Idx, T, S2>> for GenericSparseVec<Idx, T, S>
where
    Idx: Ord + Copy,
    T: Copy + Mul<Output = T> + Zero + Add<Output = T>,
    S: SparseStorage<Idx, T>,
    S2: SparseStorage<Idx, T>,
{
    type Output = T;

    fn dot(&self, rhs: &GenericSparseVec<Idx, T, S2>) -> Self::Output {
        let (lhs_indices, lhs_values) = (self.storage.indices(), self.storage.values());
        let (rhs_indices, rhs_values) = (rhs.storage.indices(), rhs.storage.values());

        if lhs_indices.len() <= rhs_indices.len() {
            dot_gallop(lhs_indices, lhs_values, rhs_indices, rhs_values)
        } else {
            dot_gallop(rhs_indices, rhs_values, lhs_indices, lhs_values)
        }
    }
}

impl<Idx, T, S, S2> Dot<GenericDenseVec<T, S2>> for GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy + Num,
    S: SparseStorage<Idx, T>,
    S2: DenseStorage<T>,
{
    type Output = T;

    /// Calculates the dot product between a sparse vector and `rhs`.
    ///
    /// The dense vector is zero beyond its length. Thus the entries of `self`
    /// with an index at or beyond the length of `rhs` do not change the
    /// result.
    ///
    /// The time depends on the number of stored entries of `self`, not on the
    /// length of `rhs`.
    ///
    /// # Panics
    ///
    /// Panics if the storage of `self` gives different numbers of indices and
    /// values.
    fn dot(&self, rhs: &GenericDenseVec<T, S2>) -> Self::Output {
        dot_mixed(rhs.values(), self.indices(), self.values())
    }
}

/// Dot product using galloping (exponential) search on the larger array.
///
/// Iterates over the smaller side element-by-element, using exponential
/// probes to skip ahead in the larger side. O(small * log large) in the
/// worst case.
///
/// The caller must pass the *smaller* side as `small_indices`/`small_values` and the
/// *larger* side as `large_indices`/`large_values` for optimal performance.
///
/// # Panics
///
/// Panics if `small_indices` and `small_values` have different lengths, or if `large_indices`
/// and `large_values` have different lengths.
#[inline]
pub fn dot_gallop<Idx, T>(
    small_indices: &[Idx],
    small_values: &[T],
    large_indices: &[Idx],
    large_values: &[T],
) -> T
where
    Idx: Ord + Copy,
    T: Copy + Add<T, Output = T> + Mul<T, Output = T> + Zero,
{
    assert_parallel_slices(small_indices, small_values);
    assert_parallel_slices(large_indices, large_values);

    let mut sum = T::zero();
    let mut cursor = 0;

    for small_position in 0..small_indices.len() {
        // SAFETY: `small_position` is bounded by `small_position < small_indices.len()` via the loop
        // `for small_position in 0..small_indices.len()`, so this access is in-bounds.
        let target = unsafe { *small_indices.get_unchecked(small_position) };

        if cursor >= large_indices.len() {
            break;
        }

        // SAFETY: `cursor < large_indices.len()` is guarded by the check above,
        // so this access is in-bounds.
        let current = unsafe { *large_indices.get_unchecked(cursor) };
        if current == target {
            // SAFETY: `small_position < small_indices.len()` by the loop range, and
            // `small_indices.len() == small_values.len()` by the assertion at the start.
            // `cursor < large_indices.len()` by the check above, and
            // `large_indices.len() == large_values.len()` by the assertion at the start.
            sum = sum
                + (unsafe {
                    *small_values.get_unchecked(small_position)
                        * *large_values.get_unchecked(cursor)
                });
            cursor += 1;
            continue;
        }
        if current > target {
            continue;
        }

        // INVARIANT: large_indices[cursor] < target.
        if let Some(position) = galloping_seek(large_indices, &mut cursor, target) {
            // SAFETY: `small_position < small_indices.len() == small_values.len()` by the loop range and
            // the assertion at the start. `position < large_indices.len()` because
            // `galloping_seek` returns a position in `large_indices`, and
            // `large_indices.len() == large_values.len()` by the assertion at the start.
            sum = sum
                + (unsafe {
                    *small_values.get_unchecked(small_position)
                        * *large_values.get_unchecked(position)
                });
        }
    }

    sum
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::TryFromIterator;
    use crate::sparse::SparseVec;
    use approx::assert_relative_eq;

    type Vector = SparseVec<usize, f64>;

    fn make_v(pairs: &[(usize, f64)]) -> Vector {
        Vector::try_from_iter(pairs.iter().copied()).unwrap()
    }

    /// Run `dot_gallop` on both orderings and verify they agree.
    fn check_all(l_i: &[usize], l_v: &[f64], r_i: &[usize], r_v: &[f64]) {
        if l_i.is_empty() || r_i.is_empty() {
            let forward = if l_i.len() <= r_i.len() {
                dot_gallop(l_i, l_v, r_i, r_v)
            } else {
                dot_gallop(r_i, r_v, l_i, l_v)
            };
            assert_relative_eq!(forward, 0.0, epsilon = 1e-12);
            return;
        }
        let forward = dot_gallop(l_i, l_v, r_i, r_v);
        let reverse = dot_gallop(r_i, r_v, l_i, l_v);
        assert_relative_eq!(forward, reverse, epsilon = 1e-12);
    }

    #[test]
    fn all_inputs_agree() {
        check_all(
            &[0, 1, 2, 4, 5],
            &[0.2, 0.5, 1.0, 2.0, 4.0],
            &[1, 2, 3, 5, 6],
            &[0.1, 0.2, 0.3, 0.4, 0.5],
        );

        check_all(
            &[0, 10, 100],
            &[1.0, 2.0, 3.0],
            &(0..500).map(|i| i * 2).collect::<Vec<_>>(),
            &(0..500).map(|i| (i as f64) * 0.1).collect::<Vec<_>>(),
        );

        check_all(
            &(0..500).map(|i| i * 2).collect::<Vec<_>>(),
            &(0..500).map(|i| (i as f64) * 0.1).collect::<Vec<_>>(),
            &[0, 10, 100],
            &[1.0, 2.0, 3.0],
        );

        check_all(
            &[0, 1, 2],
            &[1.0, 2.0, 3.0],
            &[100, 200, 300],
            &[4.0, 5.0, 6.0],
        );

        let all: Vec<usize> = (0..50).collect();
        let all_v: Vec<f64> = (0..50).map(|i| i as f64).collect();
        check_all(&all, &all_v, &all, &all_v);

        check_all(&[], &[], &[0, 1, 2], &[1.0, 2.0, 3.0]);
        check_all(&[], &[], &[], &[]);

        check_all(&[5], &[3.0], &[5], &[4.0]);
        check_all(&[5], &[3.0], &[7], &[4.0]);
    }

    #[test]
    fn dot_sparse_sparse() {
        let a = make_v(&[(0, 0.2), (1, 0.5), (2, 1.0), (4, 2.0), (5, 4.0)]);
        let b = make_v(&[(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.4), (6, 0.5)]);
        assert_relative_eq!(a.dot(&b), 1.85, epsilon = 0.001);
    }

    #[test]
    fn gallop_single_element_near_end() {
        let a_i: Vec<usize> = (0..10).map(|i| i * 2).collect(); // [0,2,4,6,8,10,12,14,16,18]
        let a_v: Vec<f64> = vec![1.0; 10];
        let b_i = [18usize];
        let b_v = [2.5f64];
        assert_eq!(dot_gallop(&b_i, &b_v, &a_i, &a_v), 2.5);
    }

    #[test]
    fn gallop_single_element_at_first() {
        let a_i: Vec<usize> = (1..=9).collect(); // [1,2,3,4,5,6,7,8,9]
        let a_v: Vec<f64> = vec![1.0; 9];
        let b_i = [1usize];
        let b_v = [3.0f64];
        assert_eq!(dot_gallop(&b_i, &b_v, &a_i, &a_v), 3.0);
    }

    #[test]
    fn gallop_single_in_middle() {
        let a_i: Vec<usize> = (1..=9).collect(); // [1,2,3,4,5,6,7,8,9]
        let a_v: Vec<f64> = (0..9).map(|i| (i + 1) as f64).collect();
        let b_i = [5usize];
        let b_v = [10.0f64];
        assert_eq!(dot_gallop(&b_i, &b_v, &a_i, &a_v), 50.0);
    }

    #[test]
    fn gallop_no_match_single() {
        let a_i: Vec<usize> = (1..=9).step_by(2).collect(); // [1,3,5,7,9]
        let a_v: Vec<f64> = vec![1.0; 5];
        let b_i = [2usize];
        let b_v = [10.0f64];
        assert_eq!(dot_gallop(&b_i, &b_v, &a_i, &a_v), 0.0);
    }
}

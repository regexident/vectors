use std::ops::{Add, Mul, Sub};

use num_traits::Zero;

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::Index;

/// The panic message of a slice pair with different lengths, for example the
/// indices and the values of a sparse storage.
pub(crate) const PARALLEL_SLICE_LENGTH_MISMATCH: &str =
    "parallel slice length mismatch. Give one value for each index.";

/// The panic message of two dense vectors with different numbers of components.
pub(crate) const DIMENSION_MISMATCH: &str =
    "dimension mismatch. Give both vectors the same number of components.";

/// Panics with [`DIMENSION_MISMATCH`] if the two lengths are different.
#[track_caller]
pub(crate) fn assert_same_dimension(lhs: usize, rhs: usize) {
    assert_eq!(lhs, rhs, "{}", DIMENSION_MISMATCH);
}

/// Panics with [`PARALLEL_SLICE_LENGTH_MISMATCH`] if `indices` and `values`
/// have different lengths.
#[track_caller]
pub(crate) const fn assert_parallel_slices<A, B>(indices: &[A], values: &[B]) {
    assert!(
        indices.len() == values.len(),
        "{}",
        PARALLEL_SLICE_LENGTH_MISMATCH
    );
}

/// Compute the dot product of a dense slice with a sparse vector's
/// index/value slices.
///
/// The dense slice is zero beyond its length. The function visits the sparse
/// entries only, so its cost does not depend on the length of the dense slice.
///
/// # Panics
///
/// Panics if `sparse_indices` and `sparse_values` have different lengths.
#[must_use]
pub(crate) fn dot_mixed<T, Idx>(dense: &[T], sparse_indices: &[Idx], sparse_values: &[T]) -> T
where
    T: Copy + Add<Output = T> + Mul<Output = T> + Zero,
    Idx: Index,
{
    assert_parallel_slices(sparse_indices, sparse_values);

    sparse_indices
        .iter()
        .zip(sparse_values)
        .fold(T::zero(), |sum, (index, value)| {
            // The indices of a borrowed vector can be in any order, so each
            // access to the dense slice is checked.
            match index.to_usize().and_then(|position| dense.get(position)) {
                Some(component) => sum + *value * *component,
                None => sum,
            }
        })
}

/// Compute the squared Euclidean distance between a dense slice and a sparse
/// vector's index/value slices.
///
/// The dense slice is zero beyond its length. Thus an entry with an index at or
/// beyond that length adds the square of its value.
///
/// The function visits each component of the dense slice and each sparse entry
/// one time. The result is correct only if the indices are strictly increasing.
///
/// # Panics
///
/// Panics if `sparse_indices` and `sparse_values` have different lengths.
#[must_use]
pub(crate) fn squared_distance_mixed<T, Idx>(
    dense: &[T],
    sparse_indices: &[Idx],
    sparse_values: &[T],
) -> T
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Zero,
    Idx: Index,
{
    assert_parallel_slices(sparse_indices, sparse_values);

    // The sum is a sum of segments. A segment is a range of dense components
    // without a sparse entry, and a sparse entry adds one term. Thus the work
    // for the dense components does not depend on the number of sparse entries,
    // and it uses the lanes of `sum_squares`.
    let mut sum = T::zero();
    let mut start = 0;

    for (index, value) in sparse_indices.iter().zip(sparse_values) {
        // The comparison is in `usize`, so the function does not count
        // positions in `Idx`. An index without a `usize` value is equal to no
        // position.
        match index.to_usize() {
            Some(position) if position >= start && position < dense.len() => {
                let delta = dense[position] - *value;

                sum = sum + sum_squares(&dense[start..position]) + delta * delta;
                start = position + 1;
            }
            // The entry is beyond the dense slice, or it is not in order.
            _ => sum = sum + *value * *value,
        }
    }

    sum + sum_squares(&dense[start..])
}

/// The number of independent accumulators in the sums over dense slices.
///
/// A sum with one accumulator is a chain of dependent additions. The compiler
/// must keep this order for floating-point numbers, so it cannot use SIMD
/// instructions. A fixed number of accumulators removes the dependency between
/// the additions, and the order of the additions stays the same for every
/// call. Thus the result is the same for every storage.
const LANES: usize = 8;

/// Adds `term(lhs, rhs)` for each pair of the two slices.
///
/// The function adds the terms of `LANES` consecutive pairs to `LANES`
/// accumulators, and it adds the accumulators in a fixed order. Then it adds
/// the terms of the pairs that are left. The order is not the order of the
/// slices, so a floating-point result can differ in the last bits from the
/// result of a sum in the order of the slices.
///
/// The caller must give slices with the same length.
#[inline]
fn lane_sum<T, F>(lhs: &[T], rhs: &[T], term: F) -> T
where
    T: Copy + Add<Output = T> + Zero,
    F: Fn(T, T) -> T,
{
    debug_assert_eq!(lhs.len(), rhs.len());

    let lhs_chunks = lhs.chunks_exact(LANES);
    let rhs_chunks = rhs.chunks_exact(LANES);
    let lhs_remainder = lhs_chunks.remainder();
    let rhs_remainder = rhs_chunks.remainder();
    let mut lanes = [T::zero(); LANES];

    for (lhs_chunk, rhs_chunk) in lhs_chunks.zip(rhs_chunks) {
        for lane in 0..LANES {
            lanes[lane] = lanes[lane] + term(lhs_chunk[lane], rhs_chunk[lane]);
        }
    }

    let mut sum = lanes.into_iter().fold(T::zero(), |sum, lane| sum + lane);

    for (lhs, rhs) in lhs_remainder.iter().zip(rhs_remainder) {
        sum = sum + term(*lhs, *rhs);
    }

    sum
}

/// The dot product of two dense slices with the same length.
#[must_use]
pub(crate) fn sum_products<T>(lhs: &[T], rhs: &[T]) -> T
where
    T: Copy + Add<Output = T> + Mul<Output = T> + Zero,
{
    lane_sum(lhs, rhs, |lhs, rhs| lhs * rhs)
}

/// The squared Euclidean distance of two dense slices with the same length.
#[must_use]
pub(crate) fn sum_squared_differences<T>(lhs: &[T], rhs: &[T]) -> T
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Zero,
{
    lane_sum(lhs, rhs, |lhs, rhs| {
        let delta = lhs - rhs;

        delta * delta
    })
}

/// The sum of the squares of the components of a dense slice.
#[must_use]
pub(crate) fn sum_squares<T>(slice: &[T]) -> T
where
    T: Copy + Add<Output = T> + Mul<Output = T> + Zero,
{
    lane_sum(slice, slice, |component, _| component * component)
}

// MARK: Unused Buffer Capacity

/// Releases the unused capacity of the two parallel buffers of a storage that
/// the constructor reserved from a size hint.
///
/// A `Vec` releases unused capacity under one of two rules. Each rule has a
/// function in this module, so a change to the policy has one place to go.
///
/// - A buffer that the constructor reserved from a size hint shrinks only if
///   less than half of its capacity is in use. A shrink allocates a new block
///   and copies the entries, so a buffer that is mostly full keeps its few
///   unused slots. This function applies the rule.
/// - A buffer that grew by doubling releases all of its unused capacity,
///   because up to half of its capacity can be unused. The function
///   `shrink_grown_buffer` applies the rule.
///
/// The function decides from `indices` for both buffers, so the two buffers
/// always have the same capacity rule. The two buffers must have the same
/// length and the same capacity.
#[cfg(feature = "alloc")]
pub(crate) fn shrink_reserved_buffers<A, B>(indices: &mut Vec<A>, values: &mut Vec<B>) {
    if indices.len() < indices.capacity() / 2 {
        indices.shrink_to_fit();
        values.shrink_to_fit();
    }
}

/// Releases all unused capacity of a buffer that grew by pushing.
///
/// A buffer that grew by doubling can have up to half of its capacity unused,
/// so the function always shrinks it. The same applies to a buffer that
/// received only the entries that passed a filter, because nothing bounds its
/// unused capacity. Use `shrink_reserved_buffers` for a buffer that the
/// constructor reserved from a size hint.
#[cfg(feature = "alloc")]
pub(crate) fn shrink_grown_buffer<T>(buffer: &mut Vec<T>) {
    buffer.shrink_to_fit();
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn dot_mixed_panics_on_different_slice_lengths() {
        // A custom storage can give slices that do not agree in length.
        let _ = dot_mixed(&[1.0], &[0_u8, 1], &[2.0]);
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn squared_distance_mixed_panics_on_different_slice_lengths() {
        // A custom storage can give slices that do not agree in length.
        let _ = squared_distance_mixed(&[1.0], &[0_u8, 1], &[2.0]);
    }

    /// Lengths around the multiples of the number of lanes.
    const LENGTHS: [usize; 9] = [0, 1, 7, 8, 9, 15, 16, 17, 100];

    #[test]
    fn sum_products_equals_the_sum_in_order_for_integers() {
        for length in LENGTHS {
            let lhs: Vec<i64> = (0..length as i64).map(|value| value - 3).collect();
            let rhs: Vec<i64> = (0..length as i64).map(|value| 2 * value + 1).collect();

            let expected: i64 = lhs.iter().zip(&rhs).map(|(lhs, rhs)| lhs * rhs).sum();

            assert_eq!(sum_products(&lhs, &rhs), expected, "length {length}");
        }
    }

    #[test]
    fn sum_squared_differences_equals_the_sum_in_order_for_integers() {
        for length in LENGTHS {
            let lhs: Vec<i64> = (0..length as i64).map(|value| value - 3).collect();
            let rhs: Vec<i64> = (0..length as i64).map(|value| 2 * value + 1).collect();

            let expected: i64 = lhs
                .iter()
                .zip(&rhs)
                .map(|(lhs, rhs)| (lhs - rhs) * (lhs - rhs))
                .sum();

            assert_eq!(
                sum_squared_differences(&lhs, &rhs),
                expected,
                "length {length}"
            );
        }
    }

    #[test]
    fn sum_squares_equals_the_sum_in_order_for_integers() {
        for length in LENGTHS {
            let slice: Vec<i64> = (0..length as i64).map(|value| value - 3).collect();

            let expected: i64 = slice.iter().map(|value| value * value).sum();

            assert_eq!(sum_squares(&slice), expected, "length {length}");
        }
    }

    #[test]
    fn sum_products_of_floats_is_close_to_the_sum_in_order() {
        for length in LENGTHS {
            let lhs: Vec<f32> = (0..length).map(|value| 0.1 * value as f32).collect();
            let rhs: Vec<f32> = (0..length)
                .map(|value| 1.0 / (1.0 + value as f32))
                .collect();

            let expected: f32 = lhs.iter().zip(&rhs).map(|(lhs, rhs)| lhs * rhs).sum();

            let actual = sum_products(&lhs, &rhs);
            assert!((actual - expected).abs() <= 1e-3 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn squared_distance_mixed_handles_entries_at_the_ends_and_beyond_the_dense_slice() {
        let dense: Vec<i64> = (1..=20).collect();
        let indices = [0_u8, 8, 19, 25];
        let values = [10_i64, -2, 3, 4];

        let mut expected = 0;
        for (position, component) in dense.iter().enumerate() {
            let value = indices
                .iter()
                .position(|index| usize::from(*index) == position)
                .map_or(0, |entry| values[entry]);

            expected += (component - value) * (component - value);
        }
        expected += 4 * 4;

        assert_eq!(squared_distance_mixed(&dense, &indices, &values), expected);
    }
}

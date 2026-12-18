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
pub(crate) fn assert_same_length(lhs: usize, rhs: usize) {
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

    let mut entries = sparse_indices.iter().zip(sparse_values).peekable();

    let dense_sum = dense
        .iter()
        .enumerate()
        .fold(T::zero(), |sum, (position, component)| {
            // The comparison is in `usize`, so the function does not count
            // positions in `Idx`. An index without a `usize` value is equal to
            // no position.
            let delta = match entries.next_if(|(index, _)| index.to_usize() == Some(position)) {
                Some((_, value)) => *component - *value,
                None => *component,
            };

            sum + delta * delta
        });

    // The entries that are left are beyond the dense slice, or they are not in
    // order. Each of them adds the square of its value.
    entries.fold(dense_sum, |sum, (_, value)| sum + *value * *value)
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
}

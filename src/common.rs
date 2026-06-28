use std::ops::{Add, Mul, Sub};

use num_traits::Zero;

use crate::Index;

/// The panic message of a slice pair with different lengths, for example the
/// indices and the values of a sparse storage.
pub(crate) const PARALLEL_SLICE_LENGTH_MISMATCH: &str =
    "parallel slice length mismatch. Give one value for each index.";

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
    assert!(
        sparse_indices.len() == sparse_values.len(),
        "{}",
        PARALLEL_SLICE_LENGTH_MISMATCH
    );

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
    assert!(
        sparse_indices.len() == sparse_values.len(),
        "{}",
        PARALLEL_SLICE_LENGTH_MISMATCH
    );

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

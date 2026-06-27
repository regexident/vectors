use std::ops::{Add, Mul};

use num_traits::Zero;

use crate::Index;

/// Compute the dot product of a dense slice with a sparse vector's
/// index/value slices.
///
/// The dense slice is zero beyond its length. The function visits the sparse
/// entries only, so its cost does not depend on the length of the dense slice.
#[must_use]
pub(crate) fn dot_mixed<T, Idx>(dense: &[T], sparse_i: &[Idx], sparse_v: &[T]) -> T
where
    T: Copy + Add<Output = T> + Mul<Output = T> + Zero,
    Idx: Index,
{
    sparse_i
        .iter()
        .zip(sparse_v)
        .fold(T::zero(), |sum, (index, value)| {
            // The indices of a borrowed vector can be in any order, so each
            // access to the dense slice is checked.
            match index.to_usize().and_then(|position| dense.get(position)) {
                Some(component) => sum + *value * *component,
                None => sum,
            }
        })
}

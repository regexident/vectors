//! The checked constructor of `SparseSlice` accepts an input exactly when the
//! two slices have the same length and the indices are strictly increasing.
//!
//! Random indices are seldom in increasing order, so one part of the inputs
//! comes from a set. The range of the indices is small, so that duplicates
//! occur.

use std::collections::BTreeSet;

use proptest::collection::{btree_set, vec};
use proptest::prelude::*;
use test_strategy::proptest;

use vectors::sparse::{SparseSlice, SparseVector};

fn indices_strategy() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        vec(0_u8..12, 0..8),
        btree_set(0_u8..12, 0..8).prop_map(|set| set.into_iter().collect()),
    ]
}

#[proptest]
fn checked_constructor_accepts_exactly_canonical_input(
    #[strategy(indices_strategy())] indices: Vec<u8>,
    // Equal lengths must be frequent, and different lengths must also occur.
    #[strategy(prop_oneof![vec(-2_i8..3, #indices.len()), vec(-2_i8..3, 0..8)])] values: Vec<i8>,
) {
    let strictly_increasing = indices
        .iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .eq(&indices);
    let canonical = strictly_increasing && indices.len() == values.len();

    let result = SparseSlice::try_from_slices(&indices, &values);

    prop_assert_eq!(result.is_ok(), canonical);

    if let Ok(vector) = result {
        prop_assert_eq!(vector.indices(), indices.as_slice());
        prop_assert_eq!(vector.values(), values.as_slice());
    }
}

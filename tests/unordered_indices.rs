//! `dot_gallop` and `inner_join` give correct results only if the indices are
//! in increasing order. These properties give them indices in any order, with
//! duplicates, and make sure that they stay memory-safe and pair only equal
//! indices. Miri detects an access outside of a slice in their `unsafe` code.
//!
//! One input is short and the other input is long, so that the functions
//! search over long distances. The short input can have indices that are
//! larger than all indices of the long input, so that a search can reach the
//! end of the long input. The ranges of the indices are small, so that the two
//! inputs usually have some indices in common.

use proptest::collection::vec;
use test_strategy::proptest;

use vectors::sparse::{dot_gallop, inner_join};

#[proptest]
fn dot_gallop_with_unordered_indices_pairs_only_equal_indices(
    #[strategy(vec(0_u8..40, 0..8))] short: Vec<u8>,
    #[strategy(vec(0_u8..32, 0..64))] long: Vec<u8>,
) {
    for (small, large) in [(&short, &long), (&long, &short)] {
        // Each value is 1, so the result is the number of pairs.
        let pairs = dot_gallop(
            small,
            &vec![1_usize; small.len()],
            large,
            &vec![1_usize; large.len()],
        );

        let limit = small.iter().filter(|index| large.contains(index)).count();
        assert!(pairs <= limit, "{pairs} pairs, but the limit is {limit}");
    }
}

#[proptest]
fn inner_join_with_unordered_indices_yields_only_common_indices(
    #[strategy(vec(0_u8..40, 0..8))] short: Vec<u8>,
    #[strategy(vec(0_u8..32, 0..64))] long: Vec<u8>,
) {
    for (left, right) in [(&short, &long), (&long, &short)] {
        // Each value is a copy of its index, so the result shows which entries
        // the join paired.
        let left_values: Vec<(u8, u8)> = left.iter().map(|&index| (index, index)).collect();
        let right_values: Vec<(u8, u8)> = right.iter().map(|&index| (index, index)).collect();

        let joined = inner_join(
            left,
            &left_values,
            right,
            &right_values,
            |_, first: &(u8, u8), second: &(u8, u8)| (first.0, second.0),
        );

        for (index, paired) in joined {
            assert_eq!(paired, (index, index));
        }
    }
}

//! `dot_gallop`, `inner_join`, and the products and distances of a `SparseSlice`
//! give correct results only if the indices are in increasing order. The
//! scaled addition gives the correct result in any order if it does not panic;
//! only the guarantee that a panic leaves `self` unchanged depends on the order.
//! These properties give them indices in any order, with duplicates, and make
//! sure that they stay memory-safe. Miri detects an access outside of a slice
//! in the `unsafe` code.
//!
//! One input is short and the other input is long, so that the functions
//! search over long distances. The short input can have indices that are
//! larger than all indices of the long input, so that a search can reach the
//! end of the long input. The ranges of the indices are small, so that the two
//! inputs usually have some indices in common.

use std::panic::{AssertUnwindSafe, catch_unwind};

use proptest::collection::vec;
use test_strategy::proptest;

use vectors::dense::{DenseArrayVec, DenseSlice, DenseVector};
use vectors::sparse::{SparseSlice, SparseVector, dot_gallop, inner_join};
use vectors::{AddScaledAssign, Distance, Dot, TryFromIterator};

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

#[proptest]
fn sparse_slice_with_unordered_indices_reads_only_its_entries(
    #[strategy(vec(0_u8..40, 0..8))] short: Vec<u8>,
    #[strategy(vec(0_u8..32, 0..64))] long: Vec<u8>,
) {
    // Some indices of the short input are beyond the dense length.
    let dense = DenseSlice::from_slice(&[1.0_f64; 32]);

    for (left, right) in [(&short, &long), (&long, &short)] {
        let (left_values, right_values) = (vec![1.0; left.len()], vec![1.0; right.len()]);
        let slice = SparseSlice::from_canonical_slices(left, &left_values);
        let other = SparseSlice::from_canonical_slices(right, &right_values);

        let entries: Vec<(u8, f64)> = left.iter().map(|&index| (index, 1.0)).collect();
        assert_eq!(slice.iter().collect::<Vec<_>>(), entries);
        assert_eq!(slice.into_iter().collect::<Vec<_>>(), entries);

        // Each value is 1. Thus a product counts pairs, and a distance counts
        // the entries and components without a pair.
        assert!(slice.dot(&other) <= left.len().min(right.len()) as f64);
        assert!(slice.dot(&dense) <= left.len() as f64);
        assert!(dense.dot(&slice) <= left.len() as f64);

        for (distance, first, second) in [
            (slice.squared_distance(&other), left.len(), right.len()),
            (dense.squared_distance(&slice), dense.len(), left.len()),
            (slice.squared_distance(&dense), left.len(), dense.len()),
        ] {
            assert!(distance >= first.abs_diff(second) as f64);
            assert!(distance <= (first + second) as f64);
        }
    }
}

#[proptest]
fn add_scaled_assign_with_unordered_indices_adds_each_entry_or_panics(
    #[strategy(vec(0_u8..40, 0..8))] short: Vec<u8>,
    #[strategy(vec(0_u8..32, 0..64))] long: Vec<u8>,
) {
    // Some indices of the short input are beyond the dense length.
    for indices in [&short, &long] {
        let values = vec![1_usize; indices.len()];
        let slice = SparseSlice::from_canonical_slices(indices, &values);
        let mut sum: DenseArrayVec<usize, 32> = DenseArrayVec::try_from_iter([0; 32]).unwrap();

        let outcome = catch_unwind(AssertUnwindSafe(|| sum.add_scaled_assign(1, &slice)));

        // An index at or beyond the dense length panics. If every index is
        // within the dense length, the call must succeed.
        if indices.iter().all(|&index| usize::from(index) < 32) {
            assert!(
                outcome.is_ok(),
                "indices within the dense length: {indices:?}"
            );
        }

        // Each value is 1, so a component counts the entries with its index.
        // Without a panic, the components must count all entries.
        if outcome.is_ok() {
            let counted: usize = sum.values().iter().sum();
            assert_eq!(counted, indices.len());

            for &index in indices {
                let entries = indices.iter().filter(|&&other| other == index).count();
                assert_eq!(sum.values()[usize::from(index)], entries);
            }
        }
    }
}

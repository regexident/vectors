//! `dot` and `squared_distance` accept each pair of storages, and the storages
//! do not change the result.
//!
//! The two fixed capacities are different, because the two sides can have
//! different capacities.

use std::collections::BTreeMap;

use proptest::collection::{btree_map, vec};
use proptest::prop_assert_eq;
use test_strategy::proptest;

use vectors::dense::{DenseArrayVec, DenseSlice, DenseVec};
use vectors::sparse::{SparseArrayVec, SparseSlice, SparseVec};
use vectors::{Distance, Dot, TryFromIterator};

/// The bits of the product and of the squared distance.
fn result_bits<L, R>(left: &L, right: &R) -> [u64; 2]
where
    L: Dot<R, Output = f64> + Distance<R, Output = f64>,
{
    [
        left.dot(right).to_bits(),
        left.squared_distance(right).to_bits(),
    ]
}

/// The results of one left operand with each storage of the right operand.
macro_rules! row {
    ($left:expr, $right:ident) => {
        [
            result_bits(&$left, &$right.0),
            result_bits(&$left, &$right.1),
            result_bits(&$left, &$right.2),
        ]
    };
}

#[proptest]
fn dense_storages_give_bit_identical_results(
    #[strategy(vec((-1e3_f64..1e3, -1e3_f64..1e3), 0..16))] components: Vec<(f64, f64)>,
) {
    let (left_values, right_values): (Vec<f64>, Vec<f64>) = components.into_iter().unzip();
    let left = (
        DenseVec::try_from_iter(left_values.iter().copied()).unwrap(),
        DenseArrayVec::<f64, 16>::try_from_iter(left_values.iter().copied()).unwrap(),
        DenseSlice::from_slice(&left_values),
    );
    let right = (
        DenseVec::try_from_iter(right_values.iter().copied()).unwrap(),
        DenseArrayVec::<f64, 32>::try_from_iter(right_values.iter().copied()).unwrap(),
        DenseSlice::from_slice(&right_values),
    );

    let results = [
        row!(left.0, right),
        row!(left.1, right),
        row!(left.2, right),
    ];

    prop_assert_eq!(results, [[results[0][0]; 3]; 3]);
}

#[proptest]
fn sparse_storages_give_bit_identical_results(
    #[strategy(btree_map(0_u16..32, -1e3_f64..1e3, 0..16))] left_entries: BTreeMap<u16, f64>,
    #[strategy(btree_map(0_u16..32, -1e3_f64..1e3, 0..16))] right_entries: BTreeMap<u16, f64>,
) {
    let (left_indices, left_values): (Vec<u16>, Vec<f64>) =
        left_entries.clone().into_iter().unzip();
    let (right_indices, right_values): (Vec<u16>, Vec<f64>) =
        right_entries.clone().into_iter().unzip();
    let left = (
        SparseVec::try_from_iter(left_entries.clone()).unwrap(),
        SparseArrayVec::<u16, f64, 16>::try_from_iter(left_entries).unwrap(),
        SparseSlice::try_from_slices(&left_indices, &left_values).unwrap(),
    );
    let right = (
        SparseVec::try_from_iter(right_entries.clone()).unwrap(),
        SparseArrayVec::<u16, f64, 32>::try_from_iter(right_entries).unwrap(),
        SparseSlice::try_from_slices(&right_indices, &right_values).unwrap(),
    );

    let results = [
        row!(left.0, right),
        row!(left.1, right),
        row!(left.2, right),
    ];

    prop_assert_eq!(results, [[results[0][0]; 3]; 3]);
}

#[proptest]
fn mixed_storages_give_bit_identical_results_in_both_directions(
    #[strategy(vec(-1e3_f64..1e3, 0..16))] components: Vec<f64>,
    #[strategy(btree_map(0_u16..32, -1e3_f64..1e3, 0..16))] entries: BTreeMap<u16, f64>,
) {
    let (indices, values): (Vec<u16>, Vec<f64>) = entries.clone().into_iter().unzip();
    let dense = (
        DenseVec::try_from_iter(components.iter().copied()).unwrap(),
        DenseArrayVec::<f64, 16>::try_from_iter(components.iter().copied()).unwrap(),
        DenseSlice::from_slice(&components),
    );
    let sparse = (
        SparseVec::try_from_iter(entries.clone()).unwrap(),
        SparseArrayVec::<u16, f64, 32>::try_from_iter(entries).unwrap(),
        SparseSlice::try_from_slices(&indices, &values).unwrap(),
    );

    let results = [
        row!(dense.0, sparse),
        row!(dense.1, sparse),
        row!(dense.2, sparse),
        row!(sparse.0, dense),
        row!(sparse.1, dense),
        row!(sparse.2, dense),
    ];

    prop_assert_eq!(results, [[results[0][0]; 3]; 6]);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn dot_panics_on_different_lengths_of_different_storages() {
    let left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0, 3.0]).unwrap();

    let _ = left.dot(&DenseSlice::from_slice(&[1.0, 2.0]));
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn squared_distance_panics_on_different_lengths_of_different_storages() {
    let right: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0, 3.0]).unwrap();

    let _ = DenseSlice::from_slice(&[1.0, 2.0]).squared_distance(&right);
}

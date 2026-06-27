//! `squared_distance` of a dense vector and a sparse vector handles the dense
//! vector as zero beyond its length.

use std::collections::BTreeMap;
use std::fmt::Debug;

use proptest::collection::{btree_map, vec};
use proptest::prelude::*;
use proptest::prop_assert_eq;
use test_strategy::proptest;

use vectors::dense::DenseVec;
use vectors::sparse::SparseVec;
use vectors::{Distance, Index, TryFromIterator};

/// A value for which all sums of squares are exact.
fn value() -> impl Strategy<Value = f64> {
    (-100_i8..100).prop_map(f64::from)
}

/// Dense components with a short length, or a length near the range of `u8`.
fn components() -> impl Strategy<Value = Vec<f64>> {
    prop_oneof![vec(value(), 0..16), vec(value(), 250..300)]
}

/// Entries with low and high indices, so that there are indices within and
/// beyond each kind of dense length.
fn entries() -> impl Strategy<Value = BTreeMap<u8, f64>> {
    btree_map(prop_oneof![0_u8..32, 240_u8..], value(), 0..16)
}

/// The squared distance, computed with `Idx` as the index type.
fn distance_with_index_type<Idx>(dense: &DenseVec<f64>, entries: &BTreeMap<u8, f64>) -> f64
where
    Idx: Index + From<u8> + Debug,
{
    let entries = entries.iter().map(|(&index, &value)| (index.into(), value));
    let sparse: SparseVec<Idx, f64> = SparseVec::try_from_iter(entries).unwrap();

    dense.squared_distance(&sparse)
}

#[proptest]
fn squared_distance_is_the_same_for_all_index_types(
    #[strategy(components())] components: Vec<f64>,
    #[strategy(entries())] entries: BTreeMap<u8, f64>,
) {
    let dense: DenseVec<f64> = DenseVec::try_from_iter(components).unwrap();

    let distances = [
        distance_with_index_type::<u8>(&dense, &entries),
        distance_with_index_type::<u16>(&dense, &entries),
        distance_with_index_type::<u32>(&dense, &entries),
        distance_with_index_type::<u64>(&dense, &entries),
        distance_with_index_type::<usize>(&dense, &entries),
    ];

    prop_assert_eq!(distances, [distances[4]; 5]);
}

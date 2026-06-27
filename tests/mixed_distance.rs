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

#[test]
fn squared_distance_accepts_a_dense_vector_longer_than_the_range_of_the_index_type() {
    let sparse: SparseVec<u8, f64> =
        SparseVec::try_from_iter([(0, 2.0), (254, 3.0), (255, 5.0)]).unwrap();

    // Each component is 1. The index 255 is beyond a dense vector of length
    // 255, so it adds 25 there, and 16 at the longer lengths.
    for (length, expected) in [(255, 283.0), (256, 274.0), (257, 275.0)] {
        let dense: DenseVec<f64> = DenseVec::try_from_iter((0..length).map(|_| 1.0)).unwrap();

        assert_eq!(dense.squared_distance(&sparse), expected, "length {length}");
        assert_eq!(sparse.squared_distance(&dense), expected, "length {length}");
    }
}

#[proptest]
fn squared_distance_equals_the_distance_of_the_dense_equivalents(
    #[strategy(components())] components: Vec<f64>,
    #[strategy(entries())] entries: BTreeMap<u8, f64>,
) {
    // Both dense equivalents cover each component and each index.
    let end = entries
        .last_key_value()
        .map_or(0, |(&index, _)| usize::from(index) + 1);
    let length = components.len().max(end);

    let mut padded = components.clone();
    padded.resize(length, 0.0);
    let mut expanded = vec![0.0; length];

    for (&index, &value) in &entries {
        expanded[usize::from(index)] = value;
    }

    let padded: DenseVec<f64> = DenseVec::try_from_iter(padded).unwrap();
    let expanded: DenseVec<f64> = DenseVec::try_from_iter(expanded).unwrap();
    let expected = padded.squared_distance(&expanded);

    let dense: DenseVec<f64> = DenseVec::try_from_iter(components).unwrap();
    let sparse: SparseVec<u8, f64> = SparseVec::try_from_iter(entries).unwrap();

    prop_assert_eq!(dense.squared_distance(&sparse), expected);
    prop_assert_eq!(sparse.squared_distance(&dense), expected);
}

/// The squared distance in both directions, computed with `Idx` as the index
/// type.
fn distances_with_index_type<Idx>(dense: &DenseVec<f64>, entries: &BTreeMap<u8, f64>) -> [f64; 2]
where
    Idx: Index + From<u8> + Debug,
{
    let entries = entries.iter().map(|(&index, &value)| (index.into(), value));
    let sparse: SparseVec<Idx, f64> = SparseVec::try_from_iter(entries).unwrap();

    [
        dense.squared_distance(&sparse),
        sparse.squared_distance(dense),
    ]
}

#[proptest]
fn squared_distance_is_the_same_for_all_index_types(
    #[strategy(components())] components: Vec<f64>,
    #[strategy(entries())] entries: BTreeMap<u8, f64>,
) {
    let dense: DenseVec<f64> = DenseVec::try_from_iter(components).unwrap();

    let distances = [
        distances_with_index_type::<u8>(&dense, &entries),
        distances_with_index_type::<u16>(&dense, &entries),
        distances_with_index_type::<u32>(&dense, &entries),
        distances_with_index_type::<u64>(&dense, &entries),
        distances_with_index_type::<usize>(&dense, &entries),
    ];

    prop_assert_eq!(distances, [[distances[4][0]; 2]; 5]);
}

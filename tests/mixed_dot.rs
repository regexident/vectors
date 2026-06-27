//! `dot` of a dense vector and a sparse vector reads the dense component at each
//! stored index. The dense vector is zero beyond its length.

use std::collections::BTreeMap;
use std::fmt::Debug;

use proptest::collection::{btree_map, vec};
use proptest::prelude::*;
use proptest::prop_assert_eq;
use test_strategy::proptest;

use vectors::dense::DenseVec;
use vectors::sparse::SparseVec;
use vectors::{Dot, Index, TryFromIterator};

#[test]
fn dot_accepts_a_dense_vector_longer_than_the_range_of_the_index_type() {
    let sparse: SparseVec<u8, f64> =
        SparseVec::try_from_iter([(0, 2.0), (254, 3.0), (255, 5.0)]).unwrap();

    // Each component is its position plus 1. The index 255 is beyond a dense
    // vector of length 255.
    for (length, expected) in [(255, 767.0), (256, 2047.0), (257, 2047.0)] {
        let dense: DenseVec<f64> = DenseVec::try_from_iter((1..=length).map(f64::from)).unwrap();

        assert_eq!(dense.dot(&sparse), expected, "length {length}");
        assert_eq!(sparse.dot(&dense), expected, "length {length}");
    }
}

/// A value for which all sums of products are exact.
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

#[proptest]
fn dot_equals_the_product_with_the_dense_equivalent(
    #[strategy(components())] components: Vec<f64>,
    #[strategy(entries())] entries: BTreeMap<u8, f64>,
) {
    let expected: f64 = components
        .iter()
        .enumerate()
        .map(|(position, component)| {
            let index = u8::try_from(position).ok();
            component * index.and_then(|index| entries.get(&index)).unwrap_or(&0.0)
        })
        .sum();
    let dense: DenseVec<f64> = DenseVec::try_from_iter(components).unwrap();
    let sparse: SparseVec<u8, f64> = SparseVec::try_from_iter(entries).unwrap();

    prop_assert_eq!(dense.dot(&sparse), expected);
    prop_assert_eq!(sparse.dot(&dense), expected);
}

#[test]
fn dot_ignores_a_u64_index_that_is_larger_than_u32_max() {
    let dense: DenseVec<f64> = DenseVec::try_from_iter([2.0, 3.0]).unwrap();
    // The lower 32 bits of the second index are 1, which is within the dense
    // vector.
    let sparse: SparseVec<u64, f64> =
        SparseVec::try_from_iter([(0, 5.0), ((1 << 32) + 1, 7.0)]).unwrap();

    assert_eq!(dense.dot(&sparse), 10.0);
    assert_eq!(sparse.dot(&dense), 10.0);
}

/// The product, computed with `Idx` as the index type.
fn dot_with_index_type<Idx>(dense: &DenseVec<f64>, entries: &BTreeMap<u8, f64>) -> f64
where
    Idx: Index + From<u8> + Debug,
{
    let entries = entries.iter().map(|(&index, &value)| (index.into(), value));
    let sparse: SparseVec<Idx, f64> = SparseVec::try_from_iter(entries).unwrap();

    dense.dot(&sparse)
}

#[proptest]
fn dot_gives_the_same_product_for_all_index_types(
    #[strategy(components())] components: Vec<f64>,
    #[strategy(entries())] entries: BTreeMap<u8, f64>,
) {
    let dense: DenseVec<f64> = DenseVec::try_from_iter(components).unwrap();

    let products = [
        dot_with_index_type::<u8>(&dense, &entries),
        dot_with_index_type::<u16>(&dense, &entries),
        dot_with_index_type::<u32>(&dense, &entries),
        dot_with_index_type::<u64>(&dense, &entries),
        dot_with_index_type::<usize>(&dense, &entries),
    ];

    prop_assert_eq!(products, [products[4]; 5]);
}

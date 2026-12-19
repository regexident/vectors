//! Fixtures that more than one integration test file uses.
//!
//! Each test file is a separate crate, so a file that does not use every item
//! gets a warning for the unused ones.
#![allow(dead_code)]

use std::collections::BTreeMap;

use proptest::collection::{btree_map, vec};
use proptest::prelude::*;

use vectors::sparse::SparseStorage;

/// A custom storage whose two slices can have different lengths.
pub struct UncheckedStorage(pub &'static [u8], pub &'static [f64]);

impl SparseStorage<u8, f64> for UncheckedStorage {
    type Iter<'a> = std::iter::Empty<(u8, f64)>;
    type IntoIter = std::iter::Empty<(u8, f64)>;

    fn len(&self) -> usize {
        self.0.len()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn indices(&self) -> &[u8] {
        self.0
    }

    fn values(&self) -> &[f64] {
        self.1
    }

    fn iter<'a>(&'a self) -> Self::Iter<'a> {
        std::iter::empty()
    }

    fn into_iter(self) -> Self::IntoIter {
        std::iter::empty()
    }
}

/// A value for which all sums of products and all sums of squares are exact.
pub fn value() -> impl Strategy<Value = f64> {
    (-100_i8..100).prop_map(f64::from)
}

/// Dense components with a short length, or a length near the range of `u8`.
pub fn components() -> impl Strategy<Value = Vec<f64>> {
    prop_oneof![vec(value(), 0..16), vec(value(), 250..300)]
}

/// Entries with low and high indices, so that there are indices within and
/// beyond each kind of dense length.
pub fn entries() -> impl Strategy<Value = BTreeMap<u8, f64>> {
    btree_map(prop_oneof![0_u8..32, 240_u8..], value(), 0..16)
}

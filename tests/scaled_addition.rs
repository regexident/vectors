//! `add_scaled_assign` computes `self = self + factor * rhs` in place. The
//! storages do not change the result.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use proptest::collection::{btree_map, vec};
use proptest::option;
use proptest::prop_assert_eq;
use test_strategy::proptest;

use vectors::TryFromIterator;
use vectors::dense::{DenseArrayVec, DenseSlice, DenseVec, DenseVector};
use vectors::prelude::*;
use vectors::sparse::{GenericSparseVec, SparseArrayVec, SparseSlice, SparseStorage, SparseVec};

/// The bits of the components.
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The bits of `left` after the addition of `factor * right`.
fn sum_bits<L, R>(mut left: L, factor: f64, right: &R) -> Vec<u64>
where
    L: AddScaledAssign<f64, R> + DenseVector<Value = f64>,
{
    left.add_scaled_assign(factor, right);

    bits(left.values())
}

#[proptest]
fn add_scaled_assign_equals_the_reference_loop_with_each_storage(
    #[strategy(vec((-1e3_f64..1e3, -1e3_f64..1e3), 0..16))] components: Vec<(f64, f64)>,
    #[strategy(-1e3_f64..1e3)] factor: f64,
) {
    let (left_values, right_values): (Vec<f64>, Vec<f64>) = components.into_iter().unzip();
    let mut expected = left_values.clone();

    for (sum, component) in expected.iter_mut().zip(&right_values) {
        *sum += factor * component;
    }

    let left_vec: DenseVec<f64> = DenseVec::try_from_iter(left_values.iter().copied()).unwrap();
    let left_array: DenseArrayVec<f64, 16> = DenseArrayVec::try_from_iter(left_values).unwrap();
    let right_vec: DenseVec<f64> = DenseVec::try_from_iter(right_values.iter().copied()).unwrap();
    let right_array: DenseArrayVec<f64, 32> =
        DenseArrayVec::try_from_iter(right_values.iter().copied()).unwrap();
    let right_slice = DenseSlice::from_slice(&right_values);

    let results = vec![
        sum_bits(left_vec.clone(), factor, &right_vec),
        sum_bits(left_vec.clone(), factor, &right_array),
        sum_bits(left_vec, factor, &right_slice),
        sum_bits(left_array.clone(), factor, &right_vec),
        sum_bits(left_array.clone(), factor, &right_array),
        sum_bits(left_array, factor, &right_slice),
    ];

    prop_assert_eq!(results, vec![bits(&expected); 6]);
}

#[test]
fn add_scaled_assign_panics_on_different_lengths_before_a_component_changes() {
    // One right side is shorter than `left`, and one is longer.
    for length in [2, 4] {
        let mut left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0, 3.0]).unwrap();
        let right: DenseVec<f64> =
            DenseVec::try_from_iter(std::iter::repeat_n(5.0, length)).unwrap();

        let message = panic_message(|| left.add_scaled_assign(2.0, &right));

        assert!(message.contains("dimension mismatch"), "{message}");
        assert_eq!(left.values(), [1.0, 2.0, 3.0], "right length {length}");
    }
}

#[test]
fn add_scaled_assign_with_factor_zero_does_not_hide_non_finite_values() {
    let mut left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0, 3.0]).unwrap();
    let right = [f64::NAN, f64::INFINITY, 4.0];

    left.add_scaled_assign(0.0, &DenseSlice::from_slice(&right));

    assert!(left.values()[0].is_nan());
    assert!(left.values()[1].is_nan());
    assert_eq!(left.values()[2], 3.0);
}

/// The message of the panic that `operation` causes.
fn panic_message(operation: impl FnOnce()) -> String {
    let payload = catch_unwind(AssertUnwindSafe(operation)).unwrap_err();

    payload.downcast_ref::<String>().unwrap().clone()
}

#[proptest]
fn add_scaled_assign_of_a_sparse_vector_equals_the_reference_loop_and_the_dense_operation(
    #[strategy(vec((-1e3_f64..1e3, option::of(-1e3_f64..1e3)), 0..16))] components: Vec<(
        f64,
        Option<f64>,
    )>,
    #[strategy(-1e3_f64..1e3)] factor: f64,
) {
    let (left_values, right_components): (Vec<f64>, Vec<Option<f64>>) =
        components.into_iter().unzip();
    let entries: Vec<(u8, f64)> = (0..)
        .zip(&right_components)
        .filter_map(|(index, component)| component.map(|value| (index, value)))
        .filter(|&(_, value)| value != 0.0)
        .collect();
    let mut expected = left_values.clone();

    for &(index, value) in &entries {
        expected[usize::from(index)] += factor * value;
    }

    let left_vec: DenseVec<f64> = DenseVec::try_from_iter(left_values.iter().copied()).unwrap();
    let left_array: DenseArrayVec<f64, 16> = DenseArrayVec::try_from_iter(left_values).unwrap();
    let (indices, values): (Vec<u8>, Vec<f64>) = entries.iter().copied().unzip();
    let right_slice = SparseSlice::from_canonical_slices(&indices, &values);
    let right_u16: SparseArrayVec<u16, f64, 16> =
        SparseArrayVec::try_from_iter(entries.iter().map(|&(index, value)| (index.into(), value)))
            .unwrap();
    let right_u32: SparseVec<u32, f64> =
        SparseVec::try_from_iter(entries.iter().map(|&(index, value)| (index.into(), value)))
            .unwrap();
    let right_u64: SparseVec<u64, f64> =
        SparseVec::try_from_iter(entries.iter().map(|&(index, value)| (index.into(), value)))
            .unwrap();
    let right_usize: SparseArrayVec<usize, f64, 16> =
        SparseArrayVec::try_from_iter(entries.iter().map(|&(index, value)| (index.into(), value)))
            .unwrap();

    let results = vec![
        sum_bits(left_vec.clone(), factor, &right_slice),
        sum_bits(left_vec.clone(), factor, &right_u16),
        sum_bits(left_vec.clone(), factor, &right_u32),
        sum_bits(left_array.clone(), factor, &right_u64),
        sum_bits(left_array.clone(), factor, &right_usize),
        sum_bits(left_array, factor, &right_slice),
    ];

    prop_assert_eq!(results, vec![bits(&expected); 6]);

    let dense_equivalent: DenseVec<f64> = DenseVec::try_from_iter(
        right_components
            .into_iter()
            .map(|component| component.unwrap_or(0.0)),
    )
    .unwrap();
    let mut dense_sum = left_vec;
    dense_sum.add_scaled_assign(factor, &dense_equivalent);

    prop_assert_eq!(dense_sum.values(), expected);
}

#[proptest]
fn add_scaled_assign_of_a_sparse_vector_adds_each_entry_or_changes_nothing(
    #[strategy(vec(-100_i32..100, 0..16))] components: Vec<i32>,
    #[strategy(btree_map(0_u8..24, 1_i32..100, 0..6))] entries: BTreeMap<u8, i32>,
    #[strategy(-10_i32..10)] factor: i32,
) {
    let fits = entries
        .keys()
        .all(|&index| usize::from(index) < components.len());
    let mut expected = components.clone();

    if fits {
        for (&index, &value) in &entries {
            expected[usize::from(index)] += factor * value;
        }
    }

    let mut sum: DenseVec<i32> = DenseVec::try_from_iter(components).unwrap();
    let sparse: SparseVec<u8, i32> = SparseVec::try_from_iter(entries).unwrap();

    let outcome = catch_unwind(AssertUnwindSafe(|| sum.add_scaled_assign(factor, &sparse)));

    prop_assert_eq!(outcome.is_ok(), fits);
    prop_assert_eq!(sum.values(), expected);
}

#[test]
fn add_scaled_assign_panics_on_an_index_at_the_dense_length_before_a_component_changes() {
    let mut left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0, 3.0]).unwrap();
    let right = SparseSlice::from_canonical_slices(&[0_u8, 3], &[5.0, 7.0]);

    let message = panic_message(|| left.add_scaled_assign(2.0, &right));

    assert!(message.contains("beyond the dense length 3"), "{message}");
    assert_eq!(left.values(), [1.0, 2.0, 3.0]);
}

#[test]
fn add_scaled_assign_accepts_an_index_one_below_the_dense_length() {
    let mut left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0, 3.0]).unwrap();
    let right = SparseSlice::from_canonical_slices(&[2_u8], &[5.0]);

    left.add_scaled_assign(2.0, &right);

    assert_eq!(left.values(), [1.0, 2.0, 13.0]);
}

#[test]
fn add_scaled_assign_panics_on_a_u64_index_that_is_larger_than_u32_max() {
    let mut left: DenseVec<f64> = DenseVec::try_from_iter([2.0, 3.0]).unwrap();
    // The lower 32 bits of the second index are 1, which is within the dense
    // vector.
    let right: SparseVec<u64, f64> =
        SparseVec::try_from_iter([(0, 5.0), ((1 << 32) + 1, 7.0)]).unwrap();

    let message = panic_message(|| left.add_scaled_assign(2.0, &right));

    assert!(message.contains("beyond the dense length 2"), "{message}");
    assert_eq!(left.values(), [2.0, 3.0]);
}

#[test]
fn add_scaled_assign_panics_on_an_unordered_index_beyond_the_dense_length() {
    let mut left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0]).unwrap();
    // The last index is within the dense vector, so a check of the last index
    // does not find the index 3.
    let right = SparseSlice::from_canonical_slices(&[3_u8, 0], &[5.0, 7.0]);

    let message = panic_message(|| left.add_scaled_assign(2.0, &right));

    assert!(message.contains("beyond the dense length 2"), "{message}");
}

#[test]
fn add_scaled_assign_of_an_empty_sparse_vector_changes_nothing() {
    for components in [&[][..], &[1.0, 2.0]] {
        let mut left: DenseVec<f64> = DenseVec::try_from_iter(components.iter().copied()).unwrap();
        let right: SparseVec<u32, f64> = SparseVec::default();

        left.add_scaled_assign(2.0, &right);

        assert_eq!(left.values(), components);
    }
}

#[test]
fn add_scaled_assign_of_a_sparse_vector_changes_only_the_stored_components() {
    let mut left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0, 3.0]).unwrap();
    let right = SparseSlice::from_canonical_slices(&[1_u8], &[5.0]);

    // A product of this factor and a zero component is NaN.
    left.add_scaled_assign(f64::INFINITY, &right);

    assert_eq!(left.values(), [1.0, f64::INFINITY, 3.0]);
}

/// A custom storage whose two slices can have different lengths.
struct UncheckedStorage(&'static [u8], &'static [f64]);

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

#[test]
fn add_scaled_assign_panics_on_different_numbers_of_indices_and_values() {
    for storage in [
        UncheckedStorage(&[0, 1], &[5.0]),
        UncheckedStorage(&[0], &[5.0, 7.0]),
    ] {
        let mut left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0]).unwrap();
        let right: GenericSparseVec<u8, f64, UncheckedStorage> = storage.into();

        let message = panic_message(|| left.add_scaled_assign(2.0, &right));

        assert!(message.contains("one value for each index"), "{message}");
        assert_eq!(left.values(), [1.0, 2.0]);
    }
}

/// An index type whose value `1` has no `usize` value.
///
/// `to_usize` returns `None` for `1`, which no standard index type can do on a
/// 64-bit host.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct UnrepresentableIndex(u8);

impl std::ops::Add for UnrepresentableIndex {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl std::ops::AddAssign for UnrepresentableIndex {
    fn add_assign(&mut self, other: Self) {
        self.0 += other.0;
    }
}

impl std::ops::Mul for UnrepresentableIndex {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self(self.0.saturating_mul(other.0))
    }
}

impl num_traits::Zero for UnrepresentableIndex {
    fn zero() -> Self {
        Self(0)
    }

    fn is_zero(&self) -> bool {
        self.0 == 0
    }
}

impl num_traits::One for UnrepresentableIndex {
    fn one() -> Self {
        Self(1)
    }
}

impl vectors::FromUsize for UnrepresentableIndex {
    fn from_usize(value: usize) -> Self {
        Self(u8::try_from(value).unwrap())
    }
}

impl vectors::ToUsize for UnrepresentableIndex {
    fn to_usize(self) -> Option<usize> {
        (self.0 != 1).then(|| usize::from(self.0))
    }
}

impl vectors::Index for UnrepresentableIndex {}

#[test]
fn add_scaled_assign_panics_on_an_index_without_a_usize_value() {
    let mut left: DenseVec<f64> = DenseVec::try_from_iter([1.0, 2.0]).unwrap();
    let right: SparseVec<UnrepresentableIndex, f64> = SparseVec::try_from_iter([
        (UnrepresentableIndex(0), 5.0),
        (UnrepresentableIndex(1), 7.0),
    ])
    .unwrap();

    let message = panic_message(|| left.add_scaled_assign(2.0, &right));

    assert!(message.contains("beyond the dense length 2"), "{message}");
    assert_eq!(left.values(), [1.0, 2.0]);
}

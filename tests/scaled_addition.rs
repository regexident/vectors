//! `add_scaled_assign` computes `self = self + factor * rhs` in place. The
//! storages do not change the result.

use std::panic::{AssertUnwindSafe, catch_unwind};

use proptest::collection::vec;
use proptest::prop_assert_eq;
use test_strategy::proptest;

use vectors::TryFromIterator;
use vectors::dense::{DenseArrayVec, DenseSlice, DenseVec, DenseVector};
use vectors::prelude::*;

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

        let panic = catch_unwind(AssertUnwindSafe(|| left.add_scaled_assign(2.0, &right)));

        let payload = panic.unwrap_err();
        let message = payload.downcast_ref::<String>().unwrap();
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

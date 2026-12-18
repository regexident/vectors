//! A sparse storage can give different numbers of indices and values. The
//! operations on two sparse vectors panic with one message in all cases, also
//! if one side is empty.

use vectors::sparse::GenericSparseVec;
use vectors::{Distance, Dot};

mod common;

use common::UncheckedStorage;

type Unchecked = GenericSparseVec<u8, f64, UncheckedStorage>;

fn vector(indices: &'static [u8], values: &'static [f64]) -> Unchecked {
    UncheckedStorage(indices, values).into()
}

/// Pairs of operands in which at least one side has a length mismatch. Some
/// pairs have an empty slice of indices.
fn mismatched_pairs() -> Vec<(Unchecked, Unchecked)> {
    vec![
        (vector(&[0, 1], &[1.0]), vector(&[1], &[2.0])),
        (vector(&[0], &[1.0, 3.0]), vector(&[1], &[2.0])),
        (vector(&[0], &[1.0]), vector(&[1, 2], &[2.0])),
        (vector(&[0], &[1.0]), vector(&[1], &[2.0, 4.0])),
        (vector(&[], &[1.0]), vector(&[1], &[2.0])),
        (vector(&[0], &[1.0]), vector(&[], &[2.0])),
        (vector(&[], &[1.0]), vector(&[], &[])),
    ]
}

#[test]
fn dot_panics_on_a_length_mismatch() {
    for (left, right) in mismatched_pairs() {
        let result = std::panic::catch_unwind(|| left.dot(&right));

        let message = *result.unwrap_err().downcast::<String>().unwrap();
        assert!(
            message.contains("parallel slice length mismatch"),
            "{message}"
        );
    }
}

#[test]
fn squared_distance_panics_on_a_length_mismatch() {
    for (left, right) in mismatched_pairs() {
        let result = std::panic::catch_unwind(|| left.squared_distance(&right));

        let message = *result.unwrap_err().downcast::<String>().unwrap();
        assert!(
            message.contains("parallel slice length mismatch"),
            "{message}"
        );
    }
}

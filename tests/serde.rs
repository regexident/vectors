//! A dense vector serializes as a sequence of its values, in each storage.

#![cfg(feature = "serde")]

use proptest::prelude::*;
use test_strategy::proptest;

use vectors::TryFromIterator;
use vectors::dense::{DenseArrayVec, DenseSlice, DenseVec, DenseVector};

#[test]
fn json_text_of_dense_vector_is_the_same_for_each_storage() {
    let values = [0.5, -1.0, 2.0];
    let heap: DenseVec<f64> = DenseVec::try_from_iter(values).unwrap();
    let inline: DenseArrayVec<f64, 4> = DenseArrayVec::try_from_iter(values).unwrap();
    let slice = DenseSlice::from_slice(&values);

    let texts = [
        serde_json::to_string(&heap).unwrap(),
        serde_json::to_string(&inline).unwrap(),
        serde_json::to_string(&slice).unwrap(),
    ];

    assert_eq!(texts, ["[0.5,-1.0,2.0]"; 3]);
}

#[proptest]
fn finite_dense_values_survive_json_and_postcard(
    #[strategy(proptest::collection::vec(-1e3_f64..1e3, 0..16))] values: Vec<f64>,
) {
    let vector: DenseVec<f64> = DenseVec::try_from_iter(values).unwrap();

    let json = serde_json::to_string(&vector).unwrap();
    let from_json: DenseVec<f64> = serde_json::from_str(&json).unwrap();
    prop_assert_eq!(from_json.values(), vector.values());

    let bytes = postcard::to_allocvec(&vector).unwrap();
    let from_postcard: DenseVec<f64> = postcard::from_bytes(&bytes).unwrap();
    prop_assert_eq!(from_postcard.values(), vector.values());
}

#[test]
fn dense_vec_reads_as_array_vec_with_exact_capacity() {
    let vector: DenseVec<f64> = DenseVec::try_from_iter([0.5, -1.0, 2.0]).unwrap();
    let json = serde_json::to_string(&vector).unwrap();

    let inline: DenseArrayVec<f64, 3> = serde_json::from_str(&json).unwrap();

    assert_eq!(inline.values(), [0.5, -1.0, 2.0]);

    let bytes = postcard::to_allocvec(&vector).unwrap();
    let inline: DenseArrayVec<f64, 3> = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(inline.values(), [0.5, -1.0, 2.0]);
}

#[test]
fn dense_vec_does_not_read_as_array_vec_with_less_capacity() {
    let vector: DenseVec<f64> = DenseVec::try_from_iter([0.5, -1.0, 2.0]).unwrap();

    let json = serde_json::to_string(&vector).unwrap();
    let error = serde_json::from_str::<DenseArrayVec<f64, 2>>(&json).unwrap_err();

    assert_eq!(error.line(), 1);
    assert_eq!(error.column(), 14);
    assert!(
        error
            .to_string()
            .starts_with("storage capacity exceeded by at least 1")
            && error.to_string().ends_with("at line 1 column 14"),
        "{error}"
    );

    let bytes = postcard::to_allocvec(&vector).unwrap();
    assert!(postcard::from_bytes::<DenseArrayVec<f64, 2>>(&bytes).is_err());
}

#[proptest]
fn arbitrary_bytes_never_panic_during_deserialization(
    #[strategy(proptest::collection::vec(any::<u8>(), 0..1024))] bytes: Vec<u8>,
) {
    let json = String::from_utf8_lossy(&bytes);

    let _ = serde_json::from_str::<DenseVec<f64>>(&json);
    let _ = serde_json::from_str::<DenseArrayVec<f64, 8>>(&json);
    let _ = postcard::from_bytes::<DenseVec<f64>>(&bytes);
    let _ = postcard::from_bytes::<DenseArrayVec<f64, 8>>(&bytes);
}

#[test]
fn postcard_length_without_values_is_an_error() {
    // A varint that claims 2^32 values, and no value bytes.
    let bytes = [0x80, 0x80, 0x80, 0x80, 0x10];

    assert!(postcard::from_bytes::<DenseVec<f64>>(&bytes).is_err());
    assert!(postcard::from_bytes::<DenseArrayVec<f64, 8>>(&bytes).is_err());
}

//! A dense vector serializes as a sequence of its values, in each storage.

#![cfg(feature = "serde")]

use vectors::TryFromIterator;
use vectors::dense::{DenseArrayVec, DenseSlice, DenseVec};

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

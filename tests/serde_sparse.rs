//! A sparse vector serializes as a structure with the fields `indices` and
//! `values`, in each storage.

#![cfg(feature = "serde")]

use serde::{Deserialize, Serialize};

use vectors::TryFromIterator;
use vectors::sparse::{SparseArrayVec, SparseSlice, SparseVec};

#[test]
fn json_text_of_sparse_vector_is_the_same_for_each_storage() {
    let entries = [(1, 0.5), (4, -2.0)];
    let heap: SparseVec<u16, f64> = SparseVec::try_from_iter(entries).unwrap();
    let inline: SparseArrayVec<u16, f64, 4> = SparseArrayVec::try_from_iter(entries).unwrap();
    let slice = SparseSlice::from_canonical_slices(&[1_u16, 4], &[0.5, -2.0]);

    let texts = [
        serde_json::to_string(&heap).unwrap(),
        serde_json::to_string(&inline).unwrap(),
        serde_json::to_string(&slice).unwrap(),
    ];

    assert_eq!(texts, [r#"{"indices":[1,4],"values":[0.5,-2.0]}"#; 3]);
}

#[test]
fn postcard_bytes_of_sparse_vector_are_the_same_for_each_storage() {
    let entries = [(1, 0.5), (4, -2.0)];
    let heap: SparseVec<u16, f64> = SparseVec::try_from_iter(entries).unwrap();
    let inline: SparseArrayVec<u16, f64, 4> = SparseArrayVec::try_from_iter(entries).unwrap();
    let slice = SparseSlice::from_canonical_slices(&[1_u16, 4], &[0.5, -2.0]);

    let bytes = postcard::to_allocvec(&heap).unwrap();

    assert_eq!(postcard::to_allocvec(&inline).unwrap(), bytes);
    assert_eq!(postcard::to_allocvec(&slice).unwrap(), bytes);
}

/// A structure with the two fields of the serialized form of a sparse vector,
/// in the order of the form.
#[derive(Serialize)]
struct Structure {
    indices: Vec<u16>,
    values: Vec<f64>,
}

#[test]
fn postcard_bytes_of_sparse_vector_are_those_of_a_structure_of_the_two_fields() {
    let vector: SparseVec<u16, f64> = SparseVec::try_from_iter([(1, 0.5), (4, -2.0)]).unwrap();

    let structure = Structure {
        indices: vec![1, 4],
        values: vec![0.5, -2.0],
    };

    assert_eq!(
        postcard::to_allocvec(&vector).unwrap(),
        postcard::to_allocvec(&structure).unwrap()
    );
}

/// A structure that accepts only the two fields of the serialized form of a
/// sparse vector.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fields {
    indices: Vec<u16>,
    values: Vec<f64>,
}

#[test]
fn serialized_sparse_vector_reads_as_a_structure_of_indices_and_values() {
    let vector: SparseVec<u16, f64> = SparseVec::try_from_iter([(3, 0.5), (8, -2.0)]).unwrap();
    let slice = SparseSlice::from_canonical_slices(&[3_u16, 8], &[0.5, -2.0]);

    for text in [
        serde_json::to_string(&vector).unwrap(),
        serde_json::to_string(&slice).unwrap(),
    ] {
        let fields: Fields = serde_json::from_str(&text).unwrap();

        assert_eq!(fields.indices, [3, 8]);
        assert_eq!(fields.values, [0.5, -2.0]);
    }
}

#[test]
fn serialized_slice_keeps_stored_zeros() {
    let slice = SparseSlice::from_canonical_slices(&[1_u16, 6], &[0.0, -2.0]);

    assert_eq!(
        serde_json::to_string(&slice).unwrap(),
        r#"{"indices":[1,6],"values":[0.0,-2.0]}"#
    );
}

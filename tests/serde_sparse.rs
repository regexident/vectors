//! A sparse vector serializes as a structure with the fields `indices` and
//! `values`, in each storage.

#![cfg(feature = "serde")]

use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use test_strategy::proptest;

use vectors::TryFromIterator;
use vectors::sparse::{SparseArrayVec, SparseSlice, SparseVec, SparseVector};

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

#[test]
fn serialized_slice_reads_as_sparse_vec_without_the_stored_zeros() {
    let slice = SparseSlice::from_canonical_slices(&[1_u16, 4, 6], &[0.5, 0.0, -2.0]);

    let json = serde_json::to_string(&slice).unwrap();
    let from_json: SparseVec<u16, f64> = serde_json::from_str(&json).unwrap();
    assert_eq!(from_json.indices(), [1, 6]);
    assert_eq!(from_json.values(), [0.5, -2.0]);

    let bytes = postcard::to_allocvec(&slice).unwrap();
    let from_postcard: SparseVec<u16, f64> = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(from_postcard.indices(), [1, 6]);
    assert_eq!(from_postcard.values(), [0.5, -2.0]);
}

#[test]
fn sparse_vec_reads_json_with_the_values_field_before_the_indices_field() {
    let text = r#"{"values":[0.5,-2.0],"indices":[1,4]}"#;

    let vector: SparseVec<u16, f64> = serde_json::from_str(text).unwrap();

    assert_eq!(vector.indices(), [1, 4]);
    assert_eq!(vector.values(), [0.5, -2.0]);
}

#[test]
fn sparse_vec_removes_stored_zeros_on_deserialization() {
    let text = r#"{"indices":[0,1,4,9],"values":[0.0,0.5,-0.0,-2.0]}"#;

    let vector: SparseVec<u16, f64> = serde_json::from_str(text).unwrap();
    assert_eq!(vector.indices(), [1, 9]);
    assert_eq!(vector.values(), [0.5, -2.0]);

    let inline: SparseArrayVec<u16, f64, 4> = serde_json::from_str(text).unwrap();
    assert_eq!(inline.indices(), [1, 9]);
    assert_eq!(inline.values(), [0.5, -2.0]);
}

#[test]
fn sparse_vec_errors_on_deserialization_with_different_lengths() {
    let text = r#"{"indices":[1,4,9],"values":[0.5,-2.0]}"#;

    let error = serde_json::from_str::<SparseVec<u16, f64>>(text).unwrap_err();
    assert!(
        error.to_string().starts_with(
            "the number of indices (3) is different from the number of values (2). \
             Give one index for each value."
        ),
        "{error}"
    );

    let error = serde_json::from_str::<SparseArrayVec<u16, f64, 4>>(text).unwrap_err();
    assert!(
        error.to_string().starts_with(
            "the number of indices (3) is different from the number of values (2). \
             Give one index for each value."
        ),
        "{error}"
    );

    // Postcard gives the two sequences one after the other.
    let bytes = postcard::to_allocvec(&(vec![1_u16, 4, 9], vec![0.5_f64, -2.0])).unwrap();
    let error = postcard::from_bytes::<SparseVec<u16, f64>>(&bytes).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);
    let error = postcard::from_bytes::<SparseArrayVec<u16, f64, 4>>(&bytes).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);

    // The other way round: fewer indices than values.
    let bytes = postcard::to_allocvec(&(vec![1_u16], vec![0.5_f64, -2.0])).unwrap();
    let error = postcard::from_bytes::<SparseVec<u16, f64>>(&bytes).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);
}

#[test]
fn sparse_vec_errors_on_deserialization_with_an_unsorted_index() {
    let text = r#"{"indices":[4,1],"values":[0.5,-2.0]}"#;

    let error = serde_json::from_str::<SparseVec<u16, f64>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("unsorted sparse-vector keys at index 1"),
        "{error}"
    );

    let error = serde_json::from_str::<SparseArrayVec<u16, f64, 4>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("unsorted sparse-vector keys at index 1"),
        "{error}"
    );

    // The same input in postcard: the indices first, then the values.
    // Postcard replaces the message of a validation error with a variant.
    let bytes = postcard::to_allocvec(&(vec![4_u16, 1], vec![0.5_f64, -2.0])).unwrap();
    let error = postcard::from_bytes::<SparseVec<u16, f64>>(&bytes).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);
    let error = postcard::from_bytes::<SparseArrayVec<u16, f64, 4>>(&bytes).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);
}

#[test]
fn sparse_vec_errors_on_deserialization_with_a_duplicate_index() {
    let text = r#"{"indices":[4,4],"values":[0.5,-2.0]}"#;

    let error = serde_json::from_str::<SparseVec<u16, f64>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("duplicate sparse-vector key 4"),
        "{error}"
    );

    let error = serde_json::from_str::<SparseArrayVec<u16, f64, 4>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("duplicate sparse-vector key 4"),
        "{error}"
    );
}

#[test]
fn sparse_vec_errors_on_deserialization_with_an_unsorted_zero_value() {
    for text in [
        r#"{"indices":[5,3],"values":[1.0,0.0]}"#,
        r#"{"indices":[5,3],"values":[0.0,1.0]}"#,
    ] {
        let error = serde_json::from_str::<SparseVec<u16, f64>>(text).unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("unsorted sparse-vector keys at index 3"),
            "{error}"
        );
    }
}

#[test]
fn sparse_vec_errors_on_deserialization_with_a_duplicate_zero_value() {
    for text in [
        r#"{"indices":[3,3],"values":[1.0,0.0]}"#,
        r#"{"indices":[3,3],"values":[0.0,1.0]}"#,
        r#"{"indices":[3,3],"values":[0.0,0.0]}"#,
    ] {
        let error = serde_json::from_str::<SparseVec<u16, f64>>(text).unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("duplicate sparse-vector key 3"),
            "{error}"
        );
    }
}

#[test]
fn sparse_vec_errors_on_deserialization_with_a_missing_field() {
    for text in [r#"{"indices":[1,4]}"#, r#"{"values":[0.5,-2.0]}"#] {
        let error = serde_json::from_str::<SparseVec<u16, f64>>(text).unwrap_err();
        assert!(error.to_string().starts_with("missing field `"), "{error}");
    }
}

#[test]
fn sparse_vec_reads_from_the_structure_of_indices_and_values_with_exact_capacity() {
    let text = r#"{"indices":[1,4],"values":[0.5,-2.0]}"#;

    let inline: SparseArrayVec<u16, f64, 2> = serde_json::from_str(text).unwrap();
    assert_eq!(inline.indices(), [1, 4]);
    assert_eq!(inline.values(), [0.5, -2.0]);

    let bytes = postcard::to_allocvec(&(vec![1_u16, 4], vec![0.5_f64, -2.0])).unwrap();
    let inline: SparseArrayVec<u16, f64, 2> = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(inline.indices(), [1, 4]);
    assert_eq!(inline.values(), [0.5, -2.0]);
}

#[test]
fn sparse_array_vec_errors_on_deserialization_with_too_many_entries() {
    let text = r#"{"indices":[1,2,4],"values":[0.5,1.0,-2.0]}"#;

    let error = serde_json::from_str::<SparseArrayVec<u16, f64, 2>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("storage capacity exceeded by at least 1"),
        "{error}"
    );

    let bytes = postcard::to_allocvec(&(vec![1_u16, 2, 4], vec![0.5_f64, 1.0, -2.0])).unwrap();
    let error = postcard::from_bytes::<SparseArrayVec<u16, f64, 2>>(&bytes).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);

    // The values field first: the deserializer reaches the third value
    // before it sees the indices.
    let text = r#"{"values":[0.5,1.0,-2.0],"indices":[1,2,4]}"#;
    let error = serde_json::from_str::<SparseArrayVec<u16, f64, 2>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("storage capacity exceeded by at least 1"),
        "{error}"
    );
}

#[test]
fn sparse_array_vec_reports_exceeded_capacity_before_an_order_error() {
    // Three entries do not fit in a capacity of 2, and the index 1 is out of
    // order. The deserializer reads the three indices into the bounded
    // buffer before it checks the order, so the capacity error wins.
    let text = r#"{"indices":[4,1,2],"values":[0.5,-2.0,1.0]}"#;

    let error = serde_json::from_str::<SparseArrayVec<u16, f64, 2>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("storage capacity exceeded by at least 1"),
        "{error}"
    );

    let bytes = postcard::to_allocvec(&(vec![4_u16, 1, 2], vec![0.5_f64, -2.0, 1.0])).unwrap();
    let error = postcard::from_bytes::<SparseArrayVec<u16, f64, 2>>(&bytes).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);

    // With a capacity that holds every entry, the order error wins.
    let error = serde_json::from_str::<SparseArrayVec<u16, f64, 3>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("unsorted sparse-vector keys at index 1"),
        "{error}"
    );
}

#[test]
fn sparse_array_vec_counts_stored_zeros_toward_the_capacity() {
    let text = r#"{"indices":[1,2,4],"values":[0.0,1.0,-2.0]}"#;

    let error = serde_json::from_str::<SparseArrayVec<u16, f64, 2>>(text).unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("storage capacity exceeded by at least 1"),
        "{error}"
    );

    let bytes = postcard::to_allocvec(&(vec![1_u16, 2, 4], vec![0.0_f64, 1.0, -2.0])).unwrap();
    let error = postcard::from_bytes::<SparseArrayVec<u16, f64, 2>>(&bytes).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);

    // Three entries fit in a capacity of 3, and the deserializer removes the
    // zero value from the vector.
    let inline: SparseArrayVec<u16, f64, 3> = serde_json::from_str(text).unwrap();
    assert_eq!(inline.indices(), [2, 4]);
    assert_eq!(inline.values(), [1.0, -2.0]);
}

#[proptest]
fn canonical_sparse_vector_survives_json_and_postcard(
    #[strategy(proptest::collection::btree_map(0_u16..64, -1e3_f64..1e3, 0..12))]
    entries: std::collections::BTreeMap<u16, f64>,
) {
    let entries: Vec<(u16, f64)> = entries
        .into_iter()
        .filter(|&(_, value)| value != 0.0)
        .collect();
    let vector: SparseVec<u16, f64> = SparseVec::try_from_iter(entries).unwrap();

    let json = serde_json::to_string(&vector).unwrap();
    let from_json: SparseVec<u16, f64> = serde_json::from_str(&json).unwrap();
    prop_assert_eq!(from_json.indices(), vector.indices());
    prop_assert_eq!(from_json.values(), vector.values());

    let bytes = postcard::to_allocvec(&vector).unwrap();
    let from_postcard: SparseVec<u16, f64> = postcard::from_bytes(&bytes).unwrap();
    prop_assert_eq!(from_postcard.indices(), vector.indices());
    prop_assert_eq!(from_postcard.values(), vector.values());
}

#[proptest]
fn arbitrary_bytes_never_panic_during_sparse_deserialization(
    #[strategy(proptest::collection::vec(any::<u8>(), 0..1024))] bytes: Vec<u8>,
) {
    let json = String::from_utf8_lossy(&bytes);

    let _ = serde_json::from_str::<SparseVec<u16, f64>>(&json);
    let _ = serde_json::from_str::<SparseArrayVec<u16, f64, 8>>(&json);
    let _ = postcard::from_bytes::<SparseVec<u16, f64>>(&bytes);
    let _ = postcard::from_bytes::<SparseArrayVec<u16, f64, 8>>(&bytes);
}

#[test]
fn postcard_indices_without_values_is_an_error() {
    // The two lengths, the indices, and no value bytes.
    let bytes = postcard::to_allocvec(&(vec![1_u16, 2, 4], Vec::<f64>::new())).unwrap();

    assert!(postcard::from_bytes::<SparseVec<u16, f64>>(&bytes).is_err());
    assert!(postcard::from_bytes::<SparseArrayVec<u16, f64, 8>>(&bytes).is_err());
}

#[test]
fn postcard_length_without_indices_is_an_error() {
    // A varint that claims 2^32 indices, and no index bytes.
    let bytes = [0x80, 0x80, 0x80, 0x80, 0x10];

    assert!(postcard::from_bytes::<SparseVec<u16, f64>>(&bytes).is_err());
    assert!(postcard::from_bytes::<SparseArrayVec<u16, f64, 8>>(&bytes).is_err());
}

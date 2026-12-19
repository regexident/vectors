use super::*;
use std::collections::BTreeMap;

use proptest::collection::vec;
use proptest::prop_assert_eq;
use test_strategy::proptest;

use crate::TryFromIterator;

#[test]
fn vec_unsorted_indices() {
    let err = SparseVecStorage::<u32, f64>::try_from_iter([(2, 1.0), (1, 2.0)]).unwrap_err();
    assert_eq!(err, SparseVecStorageError::UnsortedIndices { index: 1 });
}

#[test]
fn vec_duplicate_indices() {
    let err = SparseVecStorage::<u32, f64>::try_from_iter([(1, 1.0), (1, 2.0)]).unwrap_err();
    assert_eq!(err, SparseVecStorageError::DuplicateIndices { index: 1 });
}

#[test]
fn array_vec_capacity_exceeded() {
    let err = SparseArrayVecStorage::<u32, f64, 2>::try_from_iter([(0, 1.0), (1, 2.0), (2, 3.0)])
        .unwrap_err();
    assert_eq!(
        err,
        SparseArrayVecStorageError::StorageExceeded { excess: 1 }
    );
}

#[test]
fn array_vec_unsorted_indices() {
    let err =
        SparseArrayVecStorage::<u32, f64, 3>::try_from_iter([(2, 1.0), (1, 2.0)]).unwrap_err();
    assert_eq!(
        err,
        SparseArrayVecStorageError::UnsortedIndices { index: 1 }
    );
}

#[test]
fn array_vec_duplicate_indices() {
    let err =
        SparseArrayVecStorage::<u32, f64, 3>::try_from_iter([(1, 1.0), (1, 2.0)]).unwrap_err();
    assert_eq!(
        err,
        SparseArrayVecStorageError::DuplicateIndices { index: 1 }
    );
}

#[test]
fn vec_unsorted_indices_with_zero_value() {
    for input in [[(5, 1.0), (3, 0.0)], [(5, 0.0), (3, 1.0)]] {
        let err = SparseVecStorage::<u32, f64>::try_from_iter(input).unwrap_err();

        assert_eq!(err, SparseVecStorageError::UnsortedIndices { index: 3 });
    }
}

#[test]
fn array_vec_unsorted_indices_with_zero_value() {
    for input in [[(5, 1.0), (3, 0.0)], [(5, 0.0), (3, 1.0)]] {
        let err = SparseArrayVecStorage::<u32, f64, 3>::try_from_iter(input).unwrap_err();

        assert_eq!(
            err,
            SparseArrayVecStorageError::UnsortedIndices { index: 3 }
        );
    }
}

#[test]
fn vec_duplicate_indices_with_zero_value() {
    for input in [
        [(3, 0.0), (3, 1.0)],
        [(3, 1.0), (3, 0.0)],
        [(3, 0.0), (3, 0.0)],
    ] {
        let err = SparseVecStorage::<u32, f64>::try_from_iter(input).unwrap_err();

        assert_eq!(err, SparseVecStorageError::DuplicateIndices { index: 3 });
    }
}

#[test]
fn array_vec_duplicate_indices_with_zero_value() {
    for input in [
        [(3, 0.0), (3, 1.0)],
        [(3, 1.0), (3, 0.0)],
        [(3, 0.0), (3, 0.0)],
    ] {
        let err = SparseArrayVecStorage::<u32, f64, 3>::try_from_iter(input).unwrap_err();

        assert_eq!(
            err,
            SparseArrayVecStorageError::DuplicateIndices { index: 3 }
        );
    }
}

const SORTED_WITH_ZEROS: [(u32, f64); 6] =
    [(0, 0.0), (1, 0.5), (2, 0.0), (3, -0.0), (4, -2.0), (5, 0.0)];

#[test]
fn vec_removes_zero_values() {
    let storage = SparseVecStorage::<u32, f64>::try_from_iter(SORTED_WITH_ZEROS).unwrap();

    assert_eq!(storage.indices(), [1, 4]);
    assert_eq!(storage.values(), [0.5, -2.0]);
}

#[test]
fn array_vec_zero_values_use_no_capacity() {
    let storage = SparseArrayVecStorage::<u32, f64, 2>::try_from_iter(SORTED_WITH_ZEROS).unwrap();

    assert_eq!(storage.indices(), [1, 4]);
    assert_eq!(storage.values(), [0.5, -2.0]);
}

#[test]
fn array_vec_excess_is_a_lower_bound_of_one() {
    let err = SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([
        (0, 1.0),
        (1, 0.0),
        (2, 2.0),
        (3, 0.0),
        (4, 3.0),
    ])
    .unwrap_err();

    assert_eq!(
        err,
        SparseArrayVecStorageError::StorageExceeded { excess: 1 }
    );
}

#[test]
fn array_vec_try_from_iter_ends_for_an_iterator_without_an_end() {
    let error = SparseArrayVecStorage::<usize, f32, 4>::try_from_iter(
        (0_usize..).map(|index| (index, 1.0)),
    )
    .unwrap_err();

    assert_eq!(
        error,
        SparseArrayVecStorageError::StorageExceeded { excess: 1 }
    );
}

#[test]
fn array_vec_exceeded_capacity_before_unsorted_zero_value() {
    let err = SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([(1, 1.0), (5, 2.0), (3, 0.0)])
        .unwrap_err();

    assert_eq!(
        err,
        SparseArrayVecStorageError::StorageExceeded { excess: 1 }
    );
}

#[test]
fn array_vec_unsorted_zero_value_before_exceeded_capacity() {
    let err = SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([(5, 1.0), (3, 0.0), (7, 2.0)])
        .unwrap_err();

    assert_eq!(
        err,
        SparseArrayVecStorageError::UnsortedIndices { index: 3 }
    );
}

#[test]
fn array_vec_unsorted_entry_that_does_not_fit() {
    let err =
        SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([(5, 1.0), (3, 2.0)]).unwrap_err();

    assert_eq!(
        err,
        SparseArrayVecStorageError::UnsortedIndices { index: 3 }
    );
}

#[test]
fn array_vec_duplicate_entry_that_does_not_fit() {
    let err =
        SparseArrayVecStorage::<u32, f64, 1>::try_from_iter([(5, 1.0), (5, 2.0)]).unwrap_err();

    assert_eq!(
        err,
        SparseArrayVecStorageError::DuplicateIndices { index: 5 }
    );
}

fn change_one_index_and_one_value<S>(storage: &mut S)
where
    S: SparseStorageMut<usize, f64>,
{
    storage.indices_mut()[1] = 5;
    storage.values_mut()[2] = 4.0;
}

#[test]
fn vec_mutable_slices_change_entries() {
    let mut storage =
        SparseVecStorage::<usize, f64>::try_from_iter([(1, 0.5), (3, 2.0), (7, -1.0)]).unwrap();

    change_one_index_and_one_value(&mut storage);

    assert_eq!(storage.indices(), [1, 5, 7]);
    assert_eq!(storage.values(), [0.5, 2.0, 4.0]);
}

#[test]
fn array_vec_mutable_slices_change_entries() {
    let mut storage =
        SparseArrayVecStorage::<usize, f64, 4>::try_from_iter([(1, 0.5), (3, 2.0), (7, -1.0)])
            .unwrap();

    change_one_index_and_one_value(&mut storage);

    assert_eq!(storage.indices(), [1, 5, 7]);
    assert_eq!(storage.values(), [0.5, 2.0, 4.0]);
}

#[test]
fn vec_try_from_iter_releases_the_slots_of_zero_values() {
    // The size hint of this iterator has the lower bound `1000`, but only
    // every hundredth entry is not zero.
    let entries = (0_u32..1000).map(|index| (index, if index % 100 == 0 { 1.0_f32 } else { 0.0 }));
    let storage = SparseVecStorage::<u32, f32>::try_from_iter(entries).unwrap();

    assert_eq!(storage.len(), 10);
    assert!(storage.indices.capacity() < 100);
    assert!(storage.values.capacity() < 100);
}

#[test]
fn vec_try_from_iter_does_not_reserve_the_upper_bound() {
    // The upper bound of the size hint is `usize::MAX`, but the iterator
    // yields three entries.
    let entries = (0_usize..usize::MAX)
        .take_while(|&index| index < 3)
        .map(|index| (index, 1.0_f64));
    let storage = SparseVecStorage::<usize, f64>::try_from_iter(entries).unwrap();

    assert_eq!(storage.indices(), [0, 1, 2]);
    assert_eq!(storage.values(), [1.0, 1.0, 1.0]);
}

#[test]
fn vec_from_canonical_pairs_keeps_no_slack_for_a_filtered_iterator() {
    // The size hint of this iterator is `(0, Some(1000))`.
    let pairs = (0_u32..1000)
        .map(|index| (index, index as f32))
        .filter(|(index, _)| index % 100 == 0);
    let storage = SparseVecStorage::<u32, f32>::from_canonical_pairs(pairs);

    assert_eq!(storage.len(), 10);
    assert!(storage.indices.capacity() < 100);
    assert!(storage.values.capacity() < 100);
}

#[test]
fn vec_from_canonical_pairs_reserves_the_exact_length_of_a_sized_iterator() {
    let storage =
        SparseVecStorage::<u32, f32>::from_canonical_pairs((0_u32..1000).map(|index| (index, 1.0)));

    assert_eq!(storage.len(), 1000);
    assert_eq!(storage.indices.capacity(), 1000);
    assert_eq!(storage.values.capacity(), 1000);
}

#[test]
fn vec_from_canonical_pairs_accepts_an_unbounded_size_hint() {
    let pairs = (0_usize..usize::MAX)
        .take_while(|&index| index < 3)
        .map(|index| (index, 1.0_f64));
    let storage = SparseVecStorage::<usize, f64>::from_canonical_pairs(pairs);

    assert_eq!(storage.indices(), [0, 1, 2]);
}

#[test]
fn vec_try_from_canonical_pairs_keeps_all_pairs() {
    let storage =
        SparseVecStorage::<u32, f64>::try_from_canonical_pairs([(0, 1.0), (4, 2.0), (9, 3.0)])
            .unwrap();

    assert_eq!(storage.indices(), [0, 4, 9]);
    assert_eq!(storage.values(), [1.0, 2.0, 3.0]);
}

#[test]
fn array_vec_try_from_canonical_pairs_fills_the_capacity() {
    let storage =
        SparseArrayVecStorage::<u32, f64, 2>::try_from_canonical_pairs([(0, 1.0), (4, 2.0)])
            .unwrap();

    assert_eq!(storage.indices(), [0, 4]);
    assert_eq!(storage.values(), [1.0, 2.0]);
}

#[test]
fn array_vec_try_from_canonical_pairs_reports_pairs_that_do_not_fit() {
    let error = SparseArrayVecStorage::<u32, f64, 2>::try_from_canonical_pairs([
        (0, 1.0),
        (4, 2.0),
        (9, 3.0),
        (11, 4.0),
    ])
    .unwrap_err();

    assert_eq!(
        error,
        SparseArrayVecStorageError::StorageExceeded { excess: 1 }
    );
}

#[test]
fn vec_from_iter_lossy_keeps_the_last_value_of_each_index() {
    let storage = SparseVecStorage::<u32, i32>::from_iter_lossy([
        (4, 40),
        (2, 20),
        (4, 41),
        (2, 21),
        (9, 90),
    ]);

    assert_eq!(storage.indices(), [2, 4, 9]);
    assert_eq!(storage.values(), [21, 41, 90]);
}

#[test]
fn array_vec_from_iter_lossy_keeps_the_last_value_of_each_index() {
    let storage = SparseArrayVecStorage::<u32, i32, 8>::from_iter_lossy([
        (4, 40),
        (2, 20),
        (4, 41),
        (2, 21),
        (9, 90),
    ]);

    assert_eq!(storage.indices(), [2, 4, 9]);
    assert_eq!(storage.values(), [21, 41, 90]);
}

#[test]
fn from_iter_lossy_removes_an_index_with_a_last_zero_value() {
    let vec_storage = SparseVecStorage::<u32, i32>::from_iter_lossy([(3, 5), (1, 7), (3, 0)]);
    let array_storage =
        SparseArrayVecStorage::<u32, i32, 4>::from_iter_lossy([(3, 5), (1, 7), (3, 0)]);

    assert_eq!(vec_storage.indices(), [1]);
    assert_eq!(vec_storage.values(), [7]);
    assert_eq!(array_storage.indices(), [1]);
    assert_eq!(array_storage.values(), [7]);
}

#[test]
fn vec_from_iter_lossy_accepts_sorted_input() {
    let storage = SparseVecStorage::<u32, i32>::from_iter_lossy([(1, 0), (2, 20), (5, 50)]);

    assert_eq!(storage.indices(), [2, 5]);
    assert_eq!(storage.values(), [20, 50]);
}

#[test]
fn vec_from_iter_lossy_of_sorted_input_keeps_the_last_value_of_each_index() {
    // The indices 1 and 3 keep their last value, which is not zero. The
    // indices 2 and 4 end with a zero value, so they disappear, and the
    // earlier non-zero value of the index 4 does not come back.
    let storage = SparseVecStorage::<u32, i32>::from_iter_lossy([
        (1, 10),
        (1, 0),
        (1, 11),
        (2, 20),
        (2, 0),
        (3, 0),
        (3, 30),
        (4, 40),
        (4, 0),
        (5, 50),
        (5, 51),
        (5, 52),
    ]);

    assert_eq!(storage.indices(), [1, 3, 5]);
    assert_eq!(storage.values(), [11, 30, 52]);
}

#[test]
fn array_vec_from_iter_lossy_of_sorted_input_keeps_the_last_value_of_each_index() {
    // The indices 1 and 3 keep their last value, which is not zero. The
    // indices 2 and 4 end with a zero value, so they disappear, and the
    // earlier non-zero value of the index 4 does not come back.
    let storage = SparseArrayVecStorage::<u32, i32, 16>::from_iter_lossy([
        (1, 10),
        (1, 0),
        (1, 11),
        (2, 20),
        (2, 0),
        (3, 0),
        (3, 30),
        (4, 40),
        (4, 0),
        (5, 50),
        (5, 51),
        (5, 52),
    ]);

    assert_eq!(storage.indices(), [1, 3, 5]);
    assert_eq!(storage.values(), [11, 30, 52]);
}

#[test]
fn vec_from_iter_lossy_of_unsorted_input_with_zeros_keeps_the_last_value_of_each_index() {
    let storage = SparseVecStorage::<u32, i32>::from_iter_lossy([
        (7, 70),
        (3, 0),
        (7, 0),
        (3, 31),
        (5, 50),
        (3, 32),
        (1, 10),
        (5, 0),
        (9, 0),
        (9, 91),
    ]);

    assert_eq!(storage.indices(), [1, 3, 9]);
    assert_eq!(storage.values(), [10, 32, 91]);
}

/// Returns the entries that remain after a later entry of an index replaces
/// an earlier one and the entries with a zero value are removed.
fn reference_entries(pairs: &[(u8, i8)]) -> (Vec<u8>, Vec<i8>) {
    let mut latest = BTreeMap::new();

    for &(index, value) in pairs {
        latest.insert(index, value);
    }

    latest.into_iter().filter(|&(_, value)| value != 0).unzip()
}

#[proptest]
fn vec_from_iter_lossy_gives_the_reference_entries_for_any_input(
    #[strategy(vec((0_u8..12, -2_i8..3), 0..40))] pairs: Vec<(u8, i8)>,
) {
    let storage = SparseVecStorage::<u8, i8>::from_iter_lossy(pairs.iter().copied());
    let (indices, values) = reference_entries(&pairs);

    prop_assert_eq!(storage.indices(), indices);
    prop_assert_eq!(storage.values(), values);
}

#[proptest]
fn vec_from_iter_lossy_gives_the_reference_entries_for_sorted_input(
    #[strategy(vec((0_u8..12, -2_i8..3), 0..40))] mut pairs: Vec<(u8, i8)>,
) {
    // The stable sort keeps the order of the pairs of one index.
    pairs.sort_by_key(|pair| pair.0);

    let storage = SparseVecStorage::<u8, i8>::from_iter_lossy(pairs.iter().copied());
    let (indices, values) = reference_entries(&pairs);

    prop_assert_eq!(storage.indices(), indices);
    prop_assert_eq!(storage.values(), values);
}

#[proptest]
fn array_vec_from_iter_lossy_gives_the_reference_entries_for_any_input(
    #[strategy(vec((0_u8..12, -2_i8..3), 0..40))] pairs: Vec<(u8, i8)>,
) {
    let storage = SparseArrayVecStorage::<u8, i8, 40>::from_iter_lossy(pairs.iter().copied());
    let (indices, values) = reference_entries(&pairs);

    prop_assert_eq!(storage.indices(), indices);
    prop_assert_eq!(storage.values(), values);
}

#[proptest]
fn array_vec_from_iter_lossy_gives_the_reference_entries_for_sorted_input(
    #[strategy(vec((0_u8..12, -2_i8..3), 0..40))] mut pairs: Vec<(u8, i8)>,
) {
    // The stable sort keeps the order of the pairs of one index.
    pairs.sort_by_key(|pair| pair.0);

    let storage = SparseArrayVecStorage::<u8, i8, 40>::from_iter_lossy(pairs.iter().copied());
    let (indices, values) = reference_entries(&pairs);

    prop_assert_eq!(storage.indices(), indices);
    prop_assert_eq!(storage.values(), values);
}

#[test]
fn unsorted_error_holds_the_index_value_and_not_the_position() {
    // The entry at position 1 has the index value 4.
    let vec_error = SparseVecStorage::<u32, f64>::try_from_iter([(10, 1.0), (4, 2.0)]).unwrap_err();
    let array_error =
        SparseArrayVecStorage::<u32, f64, 4>::try_from_iter([(10, 1.0), (4, 2.0)]).unwrap_err();

    assert_eq!(
        vec_error,
        SparseVecStorageError::UnsortedIndices { index: 4 }
    );
    assert_eq!(
        array_error,
        SparseArrayVecStorageError::UnsortedIndices { index: 4 }
    );
}

#[test]
fn duplicate_error_holds_the_index_value_and_not_the_position() {
    // The entry at position 2 has the index value 9.
    let vec_error =
        SparseVecStorage::<u32, f64>::try_from_iter([(3, 1.0), (9, 2.0), (9, 3.0)]).unwrap_err();
    let array_error =
        SparseArrayVecStorage::<u32, f64, 4>::try_from_iter([(3, 1.0), (9, 2.0), (9, 3.0)])
            .unwrap_err();

    assert_eq!(
        vec_error,
        SparseVecStorageError::DuplicateIndices { index: 9 }
    );
    assert_eq!(
        array_error,
        SparseArrayVecStorageError::DuplicateIndices { index: 9 }
    );
}

#[test]
fn check_order_accepts_increasing_indices_and_tracks_the_previous_one() {
    let mut previous = None;

    assert_eq!(check_order(&mut previous, 2_u32), Ok(()));
    assert_eq!(previous, Some(2));
    assert_eq!(check_order(&mut previous, 5), Ok(()));
    assert_eq!(previous, Some(5));
}

#[test]
fn check_order_reports_the_reason() {
    let mut previous = Some(5_u32);

    assert_eq!(check_order(&mut previous, 5), Err(OrderError::Duplicate(5)));
    assert_eq!(check_order(&mut previous, 2), Err(OrderError::Unsorted(2)));
    assert_eq!(previous, Some(5));
}

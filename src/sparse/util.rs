use num_traits::Zero;

use crate::common::assert_parallel_slices;

/// Puts `(index, value)` entries in canonical order without an allocator.
///
/// The function sorts the entries by index and keeps the last entry of each
/// index in the original order. If `drop_zeros` is `true`, it then removes the
/// entries with a zero value. A zero value in the last entry of an index
/// removes the index. It does not bring back an earlier value of the index.
///
/// The function returns the number of kept entries. The kept entries are
/// `indices[..count]` and `values[..count]`, and the content after them is
/// unspecified.
///
/// The function needs one `usize` of scratch space for each entry in
/// `positions`. It does not read the content of `positions`, and it changes
/// it. The scratch space makes the order of equal indices known, so the
/// function can use an in-place heapsort, which is not stable.
///
/// If the indices are already strictly increasing, the function only moves
/// the entries that it keeps to the front. This case does not use `positions`.
///
/// # Algorithm
///
/// ```text
/// Phase 1: Build a max-heap. The key of an entry is its index, and then its
///   original position.
///
/// Phase 2: Extract the entries in descending order and filter them.
///   The kept region grows from the right: [len - kept, len).
///
///   An extraction gives the largest remaining key. Thus the first entry of
///   a run of equal indices is the entry with the last original position.
///
///   For each extracted entry at position `end`:
///     1. If its index is equal to the index of the entry that the function
///        extracted before, it is a duplicate. Discard it.
///     2. If its value is zero and `drop_zeros` is `true`, discard it.
///     3. Otherwise keep it: swap it into the kept region at
///        `len - kept - 1`, and add 1 to `kept`.
///
/// Phase 3: Move the kept region [len - kept, len) to the front [0, kept).
/// ```
///
/// # Panics
///
/// Panics if `indices`, `values`, and `positions` do not have the same length.
#[must_use]
pub fn canonicalize_entries<T, Idx>(
    indices: &mut [Idx],
    values: &mut [T],
    positions: &mut [usize],
    drop_zeros: bool,
) -> usize
where
    Idx: Ord + Copy,
    T: Zero + PartialEq + Clone,
{
    assert_parallel_slices(indices, values);
    assert!(
        indices.len() == positions.len(),
        "the scratch space must have one position for each entry."
    );

    let len = indices.len();

    if indices.windows(2).all(|pair| pair[0] < pair[1]) {
        return compact_sorted(indices, values, drop_zeros);
    }

    for (position, slot) in positions.iter_mut().enumerate() {
        *slot = position;
    }

    // Phase 1: build the max-heap.
    for start in (0..len / 2).rev() {
        sift_down(indices, values, positions, start, len);
    }

    // Phase 2: extract and filter. The kept region is [len - kept, len), and it
    // is in descending order of the indices.
    let mut kept = 0;
    let mut previous: Option<Idx> = None;

    for end in (1..len).rev() {
        // Extract the maximum, which is the root, to position `end`. The heap
        // shrinks to [0, end), and `end` becomes part of the sorted suffix.
        swap_entries(indices, values, positions, 0, end);
        sift_down(indices, values, positions, 0, end);

        let is_duplicate = previous == Some(indices[end]);
        previous = Some(indices[end]);

        if is_duplicate || (drop_zeros && values[end].is_zero()) {
            continue;
        }

        let destination = len - kept - 1;

        if destination != end {
            indices.swap(destination, end);
            values.swap(destination, end);
        }

        kept += 1;
    }

    // Position 0 holds the smallest entry. The loop above does not extract it,
    // because the heap of size 1 is already in place.
    let is_duplicate = previous == Some(indices[0]);

    if !is_duplicate && !(drop_zeros && values[0].is_zero()) {
        let destination = len - kept - 1;

        if destination != 0 {
            indices.swap(destination, 0);
            values.swap(destination, 0);
        }

        kept += 1;
    }

    // Phase 3: move the kept entries from the right side to the front.
    let kept_start = len - kept;

    for offset in 0..kept {
        indices.swap(offset, kept_start + offset);
        values.swap(offset, kept_start + offset);
    }

    kept
}

/// Moves the entries with a non-zero value to the front and keeps their order.
///
/// The indices must be strictly increasing.
fn compact_sorted<T, Idx>(indices: &mut [Idx], values: &mut [T], drop_zeros: bool) -> usize
where
    Idx: Copy,
    T: Zero + Clone,
{
    if !drop_zeros {
        return indices.len();
    }

    let mut kept = 0;

    for position in 0..indices.len() {
        if values[position].is_zero() {
            continue;
        }

        if kept != position {
            indices[kept] = indices[position];
            values[kept] = values[position].clone();
        }

        kept += 1;
    }

    kept
}

/// Keeps the last entry of each run of equal indices and removes the entries
/// with a zero value, in place.
///
/// The indices must be non-decreasing. The function moves the kept entries to
/// the front in their order, and it returns their number. The kept entries
/// are `indices[..count]` and `values[..count]`, and the content after them is
/// unspecified. A zero value in the last entry of an index removes the index.
/// It does not bring back an earlier value of the index. The function takes
/// time linear in the number of entries, and it does not clone a value.
///
/// # Panics
///
/// Panics if `indices` and `values` do not have the same length.
pub(crate) fn compact_last_of_runs<T, Idx>(indices: &mut [Idx], values: &mut [T]) -> usize
where
    Idx: Copy + PartialEq,
    T: Zero,
{
    assert_parallel_slices(indices, values);

    let len = indices.len();
    let mut kept = 0;

    for position in 0..len {
        let is_last_of_run = position + 1 == len || indices[position + 1] != indices[position];

        if !is_last_of_run || values[position].is_zero() {
            continue;
        }

        if kept != position {
            indices[kept] = indices[position];
            values.swap(kept, position);
        }

        kept += 1;
    }

    kept
}

/// Swaps two entries in the three parallel slices.
fn swap_entries<T, Idx>(
    indices: &mut [Idx],
    values: &mut [T],
    positions: &mut [usize],
    first: usize,
    second: usize,
) {
    indices.swap(first, second);
    values.swap(first, second);
    positions.swap(first, second);
}

/// Returns `true` if the entry at `left` has a larger key than the entry at
/// `right`. The key of an entry is its index, and then its original position.
fn is_greater<Idx: Ord>(indices: &[Idx], positions: &[usize], left: usize, right: usize) -> bool {
    (&indices[left], positions[left]) > (&indices[right], positions[right])
}

fn sift_down<T, Idx: Ord>(
    indices: &mut [Idx],
    values: &mut [T],
    positions: &mut [usize],
    mut root: usize,
    end: usize,
) {
    loop {
        let left = 2 * root + 1;
        let right = 2 * root + 2;
        let mut largest = root;

        if left < end && is_greater(indices, positions, left, largest) {
            largest = left;
        }

        if right < end && is_greater(indices, positions, right, largest) {
            largest = right;
        }

        if largest == root {
            break;
        }

        swap_entries(indices, values, positions, root, largest);
        root = largest;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Calls `canonicalize_entries` with scratch space of the right length.
    fn canonicalize<T, Idx>(indices: &mut [Idx], values: &mut [T], drop_zeros: bool) -> usize
    where
        Idx: Ord + Copy,
        T: Zero + PartialEq + Clone,
    {
        let mut positions = [0_usize; 16];

        canonicalize_entries(indices, values, &mut positions[..indices.len()], drop_zeros)
    }

    #[test]
    fn canonicalize_entries_single() {
        let mut indices = [3usize];
        let mut values = [42i32];
        let len = canonicalize(&mut indices, &mut values, false);
        assert_eq!(len, 1);
        assert_eq!(indices[..len], [3]);
        assert_eq!(values[..len], [42]);
    }

    #[test]
    fn canonicalize_entries_single_zero() {
        let mut indices = [3usize];
        let mut values = [0i32];
        let len = canonicalize(&mut indices, &mut values, true);
        assert_eq!(len, 0);
    }

    #[test]
    fn canonicalize_entries_two_elements() {
        let mut indices = [2, 1];
        let mut values = [20, 10];
        let len = canonicalize(&mut indices, &mut values, false);
        assert_eq!(len, 2);
        assert_eq!(&indices[..len], [1, 2]);
        assert_eq!(&values[..len], [10, 20]);
    }

    #[test]
    fn canonicalize_entries_reverse_order() {
        let mut indices = [8, 5, 3, 2, 1];
        let mut values = [10, 20, 30, 40, 50];
        let len = canonicalize(&mut indices, &mut values, false);
        assert_eq!(len, 5);
        assert_eq!(&indices[..len], [1, 2, 3, 5, 8]);
        assert_eq!(&values[..len], [50, 40, 30, 20, 10]);
    }

    #[test]
    fn canonicalize_entries_values_stay_in_sync() {
        let mut indices = [5, 3, 1, 4, 2];
        let mut values = [50, 30, 10, 40, 20];
        let len = canonicalize(&mut indices, &mut values, false);
        for position in 0..len {
            assert_eq!(values[position], indices[position] * 10);
        }
    }

    #[test]
    fn canonicalize_entries_no_dedup_no_zero() {
        let mut indices = [3, 1, 2];
        let mut values = [30, 10, 20];
        let len = canonicalize(&mut indices, &mut values, false);
        assert_eq!(len, 3);
        assert_eq!(&indices[..len], [1, 2, 3]);
        assert_eq!(&values[..len], [10, 20, 30]);
    }

    #[test]
    fn canonicalize_entries_dedup_keeps_the_last_value_of_each_index() {
        let mut indices = [2, 1, 2, 1];
        let mut values = [20, 10, 21, 11];
        let len = canonicalize(&mut indices, &mut values, false);
        assert_eq!(len, 2);
        assert_eq!(&indices[..len], [1, 2]);
        assert_eq!(&values[..len], [11, 21]);
    }

    #[test]
    fn canonicalize_entries_drops_zeros() {
        let mut indices = [2, 0, 1];
        let mut values = [0, 5, 3];
        let len = canonicalize(&mut indices, &mut values, true);
        assert_eq!(len, 2);
        assert_eq!(&indices[..len], [0, 1]);
        assert_eq!(&values[..len], [5, 3]);
    }

    #[test]
    fn canonicalize_entries_empty() {
        let mut indices: [usize; 0] = [];
        let mut values: [i32; 0] = [];
        let len = canonicalize(&mut indices, &mut values, true);
        assert_eq!(len, 0);
    }

    #[test]
    fn canonicalize_entries_all_zeros() {
        let mut indices = [1, 2, 3];
        let mut values = [0, 0, 0];
        let len = canonicalize(&mut indices, &mut values, true);
        assert_eq!(len, 0);
    }

    #[test]
    fn canonicalize_entries_all_duplicates() {
        let mut indices = [5, 5, 5];
        let mut values = [10, 20, 30];
        let len = canonicalize(&mut indices, &mut values, false);
        assert_eq!(len, 1);
        assert_eq!(indices[0], 5);
        assert_eq!(values[0], 30);
    }

    #[test]
    fn canonicalize_entries_a_last_zero_removes_the_index() {
        let mut indices = [7, 3, 7];
        let mut values = [5, 1, 0];
        let len = canonicalize(&mut indices, &mut values, true);
        assert_eq!(len, 1);
        assert_eq!(&indices[..len], [3]);
        assert_eq!(&values[..len], [1]);
    }

    #[test]
    fn canonicalize_entries_sorted_input_moves_the_non_zero_entries_to_the_front() {
        let mut indices = [1, 2, 4, 5, 9];
        let mut values = [0, 20, 0, 50, 90];
        let len = canonicalize(&mut indices, &mut values, true);
        assert_eq!(len, 3);
        assert_eq!(&indices[..len], [2, 5, 9]);
        assert_eq!(&values[..len], [20, 50, 90]);
    }

    #[test]
    fn canonicalize_entries_sorted_input_keeps_zeros_if_asked() {
        let mut indices = [1, 2, 4];
        let mut values = [0, 20, 0];
        let len = canonicalize(&mut indices, &mut values, false);
        assert_eq!(len, 3);
        assert_eq!(&indices[..len], [1, 2, 4]);
        assert_eq!(&values[..len], [0, 20, 0]);
    }

    /// Checks all inputs of length 4 with indices in `0..3` and values in `0..3`
    /// against a model that applies the last value of each index.
    #[test]
    #[cfg(feature = "std")]
    fn canonicalize_entries_equals_a_model_for_all_small_inputs() {
        const LENGTH: usize = 4;

        for code in 0..(9_usize.pow(LENGTH as u32)) {
            let mut indices = [0_u8; LENGTH];
            let mut values = [0_u8; LENGTH];
            let mut rest = code;

            for position in 0..LENGTH {
                indices[position] = (rest % 3) as u8;
                values[position] = ((rest / 3) % 3) as u8;
                rest /= 9;
            }

            for drop_zeros in [false, true] {
                let mut model = [None; 3];

                for position in 0..LENGTH {
                    model[usize::from(indices[position])] = Some(values[position]);
                }

                let expected: Vec<(u8, u8)> = model
                    .iter()
                    .enumerate()
                    .filter_map(|(index, value)| Some((index as u8, (*value)?)))
                    .filter(|(_, value)| !(drop_zeros && *value == 0))
                    .collect();

                let (mut actual_indices, mut actual_values) = (indices, values);
                let len = canonicalize(&mut actual_indices, &mut actual_values, drop_zeros);
                let actual: Vec<(u8, u8)> = actual_indices[..len]
                    .iter()
                    .copied()
                    .zip(actual_values[..len].iter().copied())
                    .collect();

                assert_eq!(
                    actual, expected,
                    "{indices:?} {values:?} drop_zeros={drop_zeros}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn canonicalize_entries_panics_with_more_indices_than_values() {
        let mut indices = [3_usize, 1, 2];
        let mut values = [1.0_f64, 2.0];

        let _ = canonicalize_entries(&mut indices, &mut values, &mut [0; 3], true);
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn canonicalize_entries_panics_with_more_values_than_indices() {
        let mut indices = [3_usize];
        let mut values = [1.0_f64, 2.0];

        let _ = canonicalize_entries(&mut indices, &mut values, &mut [0; 1], true);
    }

    #[test]
    #[should_panic(expected = "one position for each entry")]
    fn canonicalize_entries_panics_with_too_little_scratch_space() {
        let mut indices = [3_usize, 1, 2];
        let mut values = [1.0_f64, 2.0, 3.0];

        let _ = canonicalize_entries(&mut indices, &mut values, &mut [0; 2], true);
    }
}

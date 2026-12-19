use core::cmp::Ordering;

use crate::common::assert_parallel_slices;

use super::galloping_seek;

/// The result of a join between entries at matching positions.
#[derive(Clone, PartialEq, Debug)]
pub enum Join<'a, T> {
    /// An entry that is only present in the left vector.
    Left(&'a T),
    /// An entry only present in the right vector.
    Right(&'a T),
    /// An entry present in both vectors.
    Both(&'a T, &'a T),
}

/// Iterator returned by [`outer_join`].
pub struct OuterJoin<'a, T, Idx, F> {
    left_indices: &'a [Idx],
    left_values: &'a [T],
    right_indices: &'a [Idx],
    right_values: &'a [T],
    left_position: usize,
    right_position: usize,
    merge: F,
}

impl<'a, T, Idx, F> Iterator for OuterJoin<'a, T, Idx, F>
where
    Idx: Ord + Copy + 'a,
    F: Fn(Idx, Join<'a, T>) -> T,
{
    type Item = (Idx, T);

    fn next(&mut self) -> Option<Self::Item> {
        let left_done = self.left_position >= self.left_indices.len();
        let right_done = self.right_position >= self.right_indices.len();

        if left_done && right_done {
            return None;
        }

        if right_done
            || (!left_done
                && self.left_indices[self.left_position] < self.right_indices[self.right_position])
        {
            let key = self.left_indices[self.left_position];
            let item = (
                key,
                (self.merge)(key, Join::Left(&self.left_values[self.left_position])),
            );
            self.left_position += 1;

            Some(item)
        } else if left_done
            || self.right_indices[self.right_position] < self.left_indices[self.left_position]
        {
            let key = self.right_indices[self.right_position];
            let item = (
                key,
                (self.merge)(key, Join::Right(&self.right_values[self.right_position])),
            );
            self.right_position += 1;

            Some(item)
        } else {
            let key = self.left_indices[self.left_position];
            let item = (
                key,
                (self.merge)(
                    key,
                    Join::Both(
                        &self.left_values[self.left_position],
                        &self.right_values[self.right_position],
                    ),
                ),
            );
            self.left_position += 1;
            self.right_position += 1;

            Some(item)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left_remaining = self.left_indices.len() - self.left_position;
        let right_remaining = self.right_indices.len() - self.right_position;
        let max = left_remaining + right_remaining;
        let min = left_remaining.max(right_remaining);

        (min, Some(max))
    }
}

/// Apply a merge function to an outer join of two sorted sparse-vector entries.
///
/// Returns an iterator yielding `(index, merged-value)` pairs in ascending
/// index order. Indices present in only one side are merged via [`Join::Left`]
/// or [`Join::Right`]; indices present in both yield [`Join::Both`].
///
/// # Panics
///
/// Panics if `left_indices` and `left_values` have different lengths, or if `right_indices` and
/// `right_values` have different lengths.
#[must_use]
pub fn outer_join<'a, T, Idx, F>(
    left_indices: &'a [Idx],
    left_values: &'a [T],
    right_indices: &'a [Idx],
    right_values: &'a [T],
    merge: F,
) -> OuterJoin<'a, T, Idx, F>
where
    Idx: Ord + Copy + 'a,
    F: Fn(Idx, Join<'a, T>) -> T,
{
    assert_parallel_slices(left_indices, left_values);
    assert_parallel_slices(right_indices, right_values);

    OuterJoin {
        left_indices,
        left_values,
        right_indices,
        right_values,
        left_position: 0,
        right_position: 0,
        merge,
    }
}

/// A galloping inner-join iterator over two sorted index/value slice pairs.
///
/// Iterates the smaller side element-by-element and uses exponential search
/// to skip ahead in the larger side, yielding O(small * log large) comparisons.
pub struct InnerJoin<'a, T, Idx, F> {
    small_indices: &'a [Idx],
    small_values: &'a [T],
    large_indices: &'a [Idx],
    large_values: &'a [T],
    small_position: usize,
    cursor: usize,
    merge: F,
    /// `true` if the right input is the small side, so the merge function gets
    /// the left value first and the right value second.
    swapped: bool,
}

impl<'a, T, Idx, F> Iterator for InnerJoin<'a, T, Idx, F>
where
    Idx: Ord + Copy + 'a,
    F: Fn(Idx, &'a T, &'a T) -> T,
{
    type Item = (Idx, T);

    fn next(&mut self) -> Option<Self::Item> {
        while self.small_position < self.small_indices.len()
            && self.cursor < self.large_indices.len()
        {
            // SAFETY: `self.small_position < self.small_indices.len()` is verified by the
            // while condition; `small_values` is parallel to `small_indices`.
            let target = unsafe { *self.small_indices.get_unchecked(self.small_position) };
            // SAFETY: `self.cursor < self.large_indices.len()` is verified by the while
            // condition; `large_values` is parallel to `large_indices`.
            let current = unsafe { *self.large_indices.get_unchecked(self.cursor) };

            match target.cmp(&current) {
                Ordering::Equal => {
                    let item = self.merge_pair(target, self.small_position, self.cursor);
                    self.small_position += 1;
                    self.cursor += 1;
                    return Some(item);
                }
                Ordering::Less => {
                    self.small_position += 1;
                }
                Ordering::Greater => {
                    if let Some(position) =
                        galloping_seek(self.large_indices, &mut self.cursor, target)
                    {
                        let item = self.merge_pair(target, self.small_position, position);
                        self.small_position += 1;

                        return Some(item);
                    }
                    self.small_position += 1;
                }
            }
        }

        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let small_remaining = self.small_indices.len() - self.small_position;
        (0, Some(small_remaining))
    }
}

impl<'a, T, Idx, F> InnerJoin<'a, T, Idx, F>
where
    Idx: Copy,
    F: Fn(Idx, &'a T, &'a T) -> T,
{
    /// Merges the values at `small_position` and `large_position`.
    ///
    /// The merge function always gets the left value first and the right value
    /// second, also when the right input is the small side.
    fn merge_pair(&self, index: Idx, small_position: usize, large_position: usize) -> (Idx, T) {
        let (small_value, large_value) = (
            &self.small_values[small_position],
            &self.large_values[large_position],
        );

        if self.swapped {
            (index, (self.merge)(index, large_value, small_value))
        } else {
            (index, (self.merge)(index, small_value, large_value))
        }
    }
}

/// Inner join using galloping search.
///
/// Iterates the smaller of the two inputs element-by-element while the
/// larger side is searched with exponential (galloping) probes.
///
/// The merge function always receives the left value first and the right value
/// second, whichever side is the small one.
///
/// # Panics
///
/// Panics if `left_indices` and `left_values` have different lengths, or if `right_indices`
/// and `right_values` have different lengths.
#[must_use]
pub fn inner_join<'a, T, Idx, F>(
    left_indices: &'a [Idx],
    left_values: &'a [T],
    right_indices: &'a [Idx],
    right_values: &'a [T],
    merge: F,
) -> InnerJoin<'a, T, Idx, F>
where
    T: 'a,
    Idx: 'a + Ord + Copy,
    F: Fn(Idx, &'a T, &'a T) -> T,
{
    assert_parallel_slices(left_indices, left_values);
    assert_parallel_slices(right_indices, right_values);

    if left_indices.len() <= right_indices.len() {
        InnerJoin {
            small_indices: left_indices,
            small_values: left_values,
            large_indices: right_indices,
            large_values: right_values,
            small_position: 0,
            cursor: 0,
            merge,
            swapped: false,
        }
    } else {
        InnerJoin {
            small_indices: right_indices,
            small_values: right_values,
            large_indices: left_indices,
            large_values: left_values,
            small_position: 0,
            cursor: 0,
            merge,
            swapped: true,
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    fn outer_merge(_idx: u32, join: Join<'_, i32>) -> i32 {
        match join {
            Join::Left(l) => *l,
            Join::Right(r) => *r,
            Join::Both(l, r) => *l + *r,
        }
    }

    fn inner_merge(_idx: u32, l: &i32, r: &i32) -> i32 {
        *l + *r
    }

    #[test]
    fn outer_join_disjoint() {
        let left_indices = [0_u32, 2];
        let left_values = [10_i32, 20];
        let right_indices = [1_u32, 3];
        let right_values = [100_i32, 200];

        let result: Vec<_> = outer_join(
            &left_indices,
            &left_values,
            &right_indices,
            &right_values,
            outer_merge,
        )
        .collect();

        assert_eq!(result, vec![(0, 10), (1, 100), (2, 20), (3, 200)]);
    }

    #[test]
    fn outer_join_overlapping() {
        let left_indices = [0_u32, 1, 2];
        let left_values = [10_i32, 20, 30];
        let right_indices = [1_u32, 2, 3];
        let right_values = [100_i32, 200, 300];

        let result: Vec<_> = outer_join(
            &left_indices,
            &left_values,
            &right_indices,
            &right_values,
            outer_merge,
        )
        .collect();

        assert_eq!(result, vec![(0, 10), (1, 120), (2, 230), (3, 300)]);
    }

    #[test]
    fn outer_join_empty_sides() {
        let empty_indices: [u32; 0] = [];
        let empty_values: [i32; 0] = [];
        let right_indices = [1_u32, 2];
        let right_values = [100_i32, 200];

        let result: Vec<_> = outer_join(
            &empty_indices,
            &empty_values,
            &right_indices,
            &right_values,
            outer_merge,
        )
        .collect();
        assert_eq!(result, vec![(1, 100), (2, 200)]);

        let result: Vec<_> = outer_join(
            &right_indices,
            &right_values,
            &empty_indices,
            &empty_values,
            outer_merge,
        )
        .collect();
        assert_eq!(result, vec![(1, 100), (2, 200)]);

        let result: Vec<_> = outer_join(
            &empty_indices,
            &empty_values,
            &empty_indices,
            &empty_values,
            outer_merge,
        )
        .collect();
        assert!(result.is_empty());
    }

    #[test]
    fn inner_join_intersection() {
        let left_indices = [0_u32, 1, 2, 4];
        let left_values = [10_i32, 20, 30, 40];
        let right_indices = [1_u32, 2, 3, 4];
        let right_values = [100_i32, 200, 300, 400];

        let result: Vec<_> = inner_join(
            &left_indices,
            &left_values,
            &right_indices,
            &right_values,
            inner_merge,
        )
        .collect();

        assert_eq!(result, vec![(1, 120), (2, 230), (4, 440)]);
    }

    #[test]
    fn inner_join_gives_the_merge_function_the_left_value_first() {
        // A merge function that is not commutative: it subtracts the right
        // value from the left value.
        let difference = |_idx: u32, left: &i32, right: &i32| *left - *right;

        let left_indices = [0_u32, 1, 2, 4];
        let left_values = [10_i32, 20, 30, 40];
        let right_indices = [1_u32, 2, 4];
        let right_values = [100_i32, 200, 400];

        // The left side is longer, so the right side is the small side.
        let result: Vec<_> = inner_join(
            &left_indices,
            &left_values,
            &right_indices,
            &right_values,
            difference,
        )
        .collect();
        assert_eq!(result, vec![(1, -80), (2, -170), (4, -360)]);

        // The left side is shorter, so the left side is the small side.
        let result: Vec<_> = inner_join(
            &right_indices,
            &right_values,
            &left_indices,
            &left_values,
            difference,
        )
        .collect();
        assert_eq!(result, vec![(1, 80), (2, 170), (4, 360)]);
    }

    #[test]
    fn inner_join_no_overlap() {
        let left_indices = [0_u32, 2, 4];
        let left_values = [10_i32, 20, 30];
        let right_indices = [1_u32, 3, 5];
        let right_values = [100_i32, 200, 300];

        let result: Vec<_> = inner_join(
            &left_indices,
            &left_values,
            &right_indices,
            &right_values,
            inner_merge,
        )
        .collect();

        assert!(result.is_empty());
    }

    #[test]
    fn inner_join_empty_sides() {
        let empty_indices: [u32; 0] = [];
        let empty_values: [i32; 0] = [];
        let right_indices = [1_u32, 2];
        let right_values = [100_i32, 200];

        let result: Vec<_> = inner_join(
            &empty_indices,
            &empty_values,
            &right_indices,
            &right_values,
            inner_merge,
        )
        .collect();
        assert!(result.is_empty());

        let result: Vec<_> = inner_join(
            &right_indices,
            &right_values,
            &empty_indices,
            &empty_values,
            inner_merge,
        )
        .collect();
        assert!(result.is_empty());

        let result: Vec<_> = inner_join(
            &empty_indices,
            &empty_values,
            &empty_indices,
            &empty_values,
            inner_merge,
        )
        .collect();
        assert!(result.is_empty());
    }

    #[test]
    fn size_hints_are_bounded() {
        let left_indices = [0_u32, 1, 2];
        let left_values = [10_i32, 20, 30];
        let right_indices = [1_u32, 2, 3, 4];
        let right_values = [100_i32, 200, 300, 400];

        let outer = outer_join(
            &left_indices,
            &left_values,
            &right_indices,
            &right_values,
            outer_merge,
        );
        assert_eq!(outer.size_hint(), (4, Some(7)));

        let inner = inner_join(
            &left_indices,
            &left_values,
            &right_indices,
            &right_values,
            inner_merge,
        );
        assert_eq!(inner.size_hint(), (0, Some(3)));
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn outer_join_panics_with_an_extra_left_value() {
        let _ = outer_join(&[0_u32, 1], &[1, 2, 3], &[1_u32], &[4], outer_merge);
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn outer_join_panics_with_a_missing_left_value() {
        let _ = outer_join(&[0_u32, 1], &[1], &[1_u32], &[4], outer_merge);
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn outer_join_panics_with_an_extra_right_value() {
        let _ = outer_join(&[0_u32], &[1], &[1_u32], &[4, 5], outer_merge);
    }

    #[test]
    #[should_panic(expected = "parallel slice length mismatch")]
    fn outer_join_panics_with_a_missing_right_value() {
        let _ = outer_join(&[0_u32], &[1], &[1_u32, 2], &[4], outer_merge);
    }
}

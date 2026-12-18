use core::cmp::Ordering;

use crate::common::PARALLEL_SLICE_LENGTH_MISMATCH;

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
    left_i: &'a [Idx],
    left_v: &'a [T],
    right_i: &'a [Idx],
    right_v: &'a [T],
    left_pos: usize,
    right_pos: usize,
    merge: F,
}

impl<'a, T, Idx, F> Iterator for OuterJoin<'a, T, Idx, F>
where
    Idx: Ord + Copy + 'a,
    F: Fn(Idx, Join<'a, T>) -> T,
{
    type Item = (Idx, T);

    fn next(&mut self) -> Option<Self::Item> {
        let left_done = self.left_pos >= self.left_i.len();
        let right_done = self.right_pos >= self.right_i.len();

        if left_done && right_done {
            return None;
        }

        if right_done || (!left_done && self.left_i[self.left_pos] < self.right_i[self.right_pos]) {
            let key = self.left_i[self.left_pos];
            let item = (
                key,
                (self.merge)(key, Join::Left(&self.left_v[self.left_pos])),
            );
            self.left_pos += 1;

            Some(item)
        } else if left_done || self.right_i[self.right_pos] < self.left_i[self.left_pos] {
            let key = self.right_i[self.right_pos];
            let item = (
                key,
                (self.merge)(key, Join::Right(&self.right_v[self.right_pos])),
            );
            self.right_pos += 1;

            Some(item)
        } else {
            let key = self.left_i[self.left_pos];
            let item = (
                key,
                (self.merge)(
                    key,
                    Join::Both(&self.left_v[self.left_pos], &self.right_v[self.right_pos]),
                ),
            );
            self.left_pos += 1;
            self.right_pos += 1;

            Some(item)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left_remaining = self.left_i.len() - self.left_pos;
        let right_remaining = self.right_i.len() - self.right_pos;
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
/// Panics if `left_i` and `left_v` have different lengths, or if `right_i` and
/// `right_v` have different lengths.
#[must_use]
pub fn outer_join<'a, T, Idx, F>(
    left_i: &'a [Idx],
    left_v: &'a [T],
    right_i: &'a [Idx],
    right_v: &'a [T],
    merge: F,
) -> OuterJoin<'a, T, Idx, F>
where
    Idx: Ord + Copy + 'a,
    F: Fn(Idx, Join<'a, T>) -> T,
{
    assert!(
        left_i.len() == left_v.len(),
        "{}",
        PARALLEL_SLICE_LENGTH_MISMATCH
    );
    assert!(
        right_i.len() == right_v.len(),
        "{}",
        PARALLEL_SLICE_LENGTH_MISMATCH
    );

    OuterJoin {
        left_i,
        left_v,
        right_i,
        right_v,
        left_pos: 0,
        right_pos: 0,
        merge,
    }
}

/// A galloping inner-join iterator over two sorted index/value slice pairs.
///
/// Iterates the smaller side element-by-element and uses exponential search
/// to skip ahead in the larger side, yielding O(small * log large) comparisons.
pub struct InnerJoin<'a, T, Idx, F> {
    small_i: &'a [Idx],
    small_v: &'a [T],
    large_i: &'a [Idx],
    large_v: &'a [T],
    small_pos: usize,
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
        while self.small_pos < self.small_i.len() && self.cursor < self.large_i.len() {
            // SAFETY: `self.small_pos < self.small_i.len()` is verified by the
            // while condition; `small_v` is parallel to `small_i`.
            let target = unsafe { *self.small_i.get_unchecked(self.small_pos) };
            // SAFETY: `self.cursor < self.large_i.len()` is verified by the while
            // condition; `large_v` is parallel to `large_i`.
            let current = unsafe { *self.large_i.get_unchecked(self.cursor) };

            match target.cmp(&current) {
                Ordering::Equal => {
                    let item = self.merge_pair(target, self.small_pos, self.cursor);
                    self.small_pos += 1;
                    self.cursor += 1;
                    return Some(item);
                }
                Ordering::Less => {
                    self.small_pos += 1;
                }
                Ordering::Greater => {
                    if let Some(pos) = galloping_seek(self.large_i, &mut self.cursor, target) {
                        let item = self.merge_pair(target, self.small_pos, pos);
                        self.small_pos += 1;

                        return Some(item);
                    }
                    self.small_pos += 1;
                }
            }
        }

        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let small_remaining = self.small_i.len() - self.small_pos;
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
        let (small_value, large_value) =
            (&self.small_v[small_position], &self.large_v[large_position]);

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
/// Panics if `left_i` and `left_v` have different lengths, or if `right_i`
/// and `right_v` have different lengths.
#[must_use]
pub fn inner_join<'a, T, Idx, F>(
    left_i: &'a [Idx],
    left_v: &'a [T],
    right_i: &'a [Idx],
    right_v: &'a [T],
    merge: F,
) -> InnerJoin<'a, T, Idx, F>
where
    T: 'a,
    Idx: 'a + Ord + Copy,
    F: Fn(Idx, &'a T, &'a T) -> T,
{
    assert!(
        left_i.len() == left_v.len(),
        "{}",
        PARALLEL_SLICE_LENGTH_MISMATCH
    );
    assert!(
        right_i.len() == right_v.len(),
        "{}",
        PARALLEL_SLICE_LENGTH_MISMATCH
    );

    if left_i.len() <= right_i.len() {
        InnerJoin {
            small_i: left_i,
            small_v: left_v,
            large_i: right_i,
            large_v: right_v,
            small_pos: 0,
            cursor: 0,
            merge,
            swapped: false,
        }
    } else {
        InnerJoin {
            small_i: right_i,
            small_v: right_v,
            large_i: left_i,
            large_v: left_v,
            small_pos: 0,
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
        let left_i = [0_u32, 2];
        let left_v = [10_i32, 20];
        let right_i = [1_u32, 3];
        let right_v = [100_i32, 200];

        let result: Vec<_> =
            outer_join(&left_i, &left_v, &right_i, &right_v, outer_merge).collect();

        assert_eq!(result, vec![(0, 10), (1, 100), (2, 20), (3, 200)]);
    }

    #[test]
    fn outer_join_overlapping() {
        let left_i = [0_u32, 1, 2];
        let left_v = [10_i32, 20, 30];
        let right_i = [1_u32, 2, 3];
        let right_v = [100_i32, 200, 300];

        let result: Vec<_> =
            outer_join(&left_i, &left_v, &right_i, &right_v, outer_merge).collect();

        assert_eq!(result, vec![(0, 10), (1, 120), (2, 230), (3, 300)]);
    }

    #[test]
    fn outer_join_empty_sides() {
        let empty_i: [u32; 0] = [];
        let empty_v: [i32; 0] = [];
        let right_i = [1_u32, 2];
        let right_v = [100_i32, 200];

        let result: Vec<_> =
            outer_join(&empty_i, &empty_v, &right_i, &right_v, outer_merge).collect();
        assert_eq!(result, vec![(1, 100), (2, 200)]);

        let result: Vec<_> =
            outer_join(&right_i, &right_v, &empty_i, &empty_v, outer_merge).collect();
        assert_eq!(result, vec![(1, 100), (2, 200)]);

        let result: Vec<_> =
            outer_join(&empty_i, &empty_v, &empty_i, &empty_v, outer_merge).collect();
        assert!(result.is_empty());
    }

    #[test]
    fn inner_join_intersection() {
        let left_i = [0_u32, 1, 2, 4];
        let left_v = [10_i32, 20, 30, 40];
        let right_i = [1_u32, 2, 3, 4];
        let right_v = [100_i32, 200, 300, 400];

        let result: Vec<_> =
            inner_join(&left_i, &left_v, &right_i, &right_v, inner_merge).collect();

        assert_eq!(result, vec![(1, 120), (2, 230), (4, 440)]);
    }

    #[test]
    fn inner_join_gives_the_merge_function_the_left_value_first() {
        // A merge function that is not commutative: it subtracts the right
        // value from the left value.
        let difference = |_idx: u32, left: &i32, right: &i32| *left - *right;

        let left_i = [0_u32, 1, 2, 4];
        let left_v = [10_i32, 20, 30, 40];
        let right_i = [1_u32, 2, 4];
        let right_v = [100_i32, 200, 400];

        // The left side is longer, so the right side is the small side.
        let result: Vec<_> = inner_join(&left_i, &left_v, &right_i, &right_v, difference).collect();
        assert_eq!(result, vec![(1, -80), (2, -170), (4, -360)]);

        // The left side is shorter, so the left side is the small side.
        let result: Vec<_> = inner_join(&right_i, &right_v, &left_i, &left_v, difference).collect();
        assert_eq!(result, vec![(1, 80), (2, 170), (4, 360)]);
    }

    #[test]
    fn inner_join_no_overlap() {
        let left_i = [0_u32, 2, 4];
        let left_v = [10_i32, 20, 30];
        let right_i = [1_u32, 3, 5];
        let right_v = [100_i32, 200, 300];

        let result: Vec<_> =
            inner_join(&left_i, &left_v, &right_i, &right_v, inner_merge).collect();

        assert!(result.is_empty());
    }

    #[test]
    fn inner_join_empty_sides() {
        let empty: [u32; 0] = [];
        let empty_v: [i32; 0] = [];
        let right_i = [1_u32, 2];
        let right_v = [100_i32, 200];

        let result: Vec<_> =
            inner_join(&empty, &empty_v, &right_i, &right_v, inner_merge).collect();
        assert!(result.is_empty());

        let result: Vec<_> =
            inner_join(&right_i, &right_v, &empty, &empty_v, inner_merge).collect();
        assert!(result.is_empty());

        let result: Vec<_> = inner_join(&empty, &empty_v, &empty, &empty_v, inner_merge).collect();
        assert!(result.is_empty());
    }

    #[test]
    fn size_hints_are_bounded() {
        let left_i = [0_u32, 1, 2];
        let left_v = [10_i32, 20, 30];
        let right_i = [1_u32, 2, 3, 4];
        let right_v = [100_i32, 200, 300, 400];

        let outer = outer_join(&left_i, &left_v, &right_i, &right_v, outer_merge);
        assert_eq!(outer.size_hint(), (4, Some(7)));

        let inner = inner_join(&left_i, &left_v, &right_i, &right_v, inner_merge);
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

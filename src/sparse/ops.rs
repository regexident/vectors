use std::ops::{Add, Mul, MulAssign, Sub};

use num_traits::{MulAdd, Zero};

use crate::{
    Index,
    sparse::{
        FromCanonicalPairs, Join, SparseStorageMut, SparseVector, TryFromCanonicalPairs, outer_join,
    },
};

use super::{GenericSparseVec, SparseStorage};

/// The panic message of an operator whose result does not fit in the storage.
const CAPACITY_EXCEEDED: &str = "the sparse result has more entries than the capacity of the storage. \
     Use a larger capacity, use a vector with a `Vec` storage, or use a checked operation.";

/// Builds a storage from `items` and panics if the storage discards a pair.
///
/// A storage with a fixed capacity discards the pairs that do not fit. It
/// either leaves them in `items` or takes them and drops them. The function
/// counts the pairs that the storage takes from `items`. The storage holds
/// every pair if its length is equal to this count and no pair is left in
/// `items`.
fn build_or_panic<Idx, T, S>(mut items: impl Iterator<Item = (Idx, T)>) -> S
where
    S: SparseStorage<Idx, T> + FromCanonicalPairs<Idx, T>,
{
    let mut taken = 0_usize;
    let storage = S::from_canonical_pairs(items.by_ref().inspect(|_| taken += 1));

    assert!(
        storage.len() == taken && items.next().is_none(),
        "{}",
        CAPACITY_EXCEEDED
    );

    storage
}

/// The entries of `lhs + rhs` in canonical order.
fn sum_entries<'a, Idx, T, S>(lhs: &'a S, rhs: &'a S) -> impl Iterator<Item = (Idx, T)>
where
    Idx: Index + 'a,
    T: Copy + Add<Output = T> + Zero + 'a,
    S: SparseStorage<Idx, T>,
{
    outer_join(
        lhs.indices(),
        lhs.values(),
        rhs.indices(),
        rhs.values(),
        |_index, join| match join {
            Join::Left(lhs) => *lhs,
            Join::Right(rhs) => *rhs,
            Join::Both(lhs, rhs) => *lhs + *rhs,
        },
    )
    .filter(|(_, value)| !value.is_zero())
}

/// The entries of `lhs - rhs` in canonical order.
fn difference_entries<'a, Idx, T, S>(lhs: &'a S, rhs: &'a S) -> impl Iterator<Item = (Idx, T)>
where
    Idx: Index + 'a,
    T: Copy + Sub<Output = T> + Zero + 'a,
    S: SparseStorage<Idx, T>,
{
    outer_join(
        lhs.indices(),
        lhs.values(),
        rhs.indices(),
        rhs.values(),
        |_index, join| match join {
            Join::Left(lhs) => *lhs,
            Join::Right(rhs) => T::zero() - *rhs,
            Join::Both(lhs, rhs) => *lhs - *rhs,
        },
    )
    .filter(|(_, value)| !value.is_zero())
}

/// The entries of `lhs * factor + rhs` in canonical order.
fn mul_add_entries<'a, Idx, T, S>(
    lhs: &'a S,
    factor: T,
    rhs: &'a S,
) -> impl Iterator<Item = (Idx, T)>
where
    Idx: Index + 'a,
    T: Copy + Mul<Output = T> + Add<Output = T> + Zero + 'a,
    S: SparseStorage<Idx, T>,
{
    outer_join(
        lhs.indices(),
        lhs.values(),
        rhs.indices(),
        rhs.values(),
        move |_index, join| match join {
            Join::Left(lhs) => *lhs * factor,
            Join::Right(rhs) => *rhs,
            Join::Both(lhs, rhs) => (*lhs * factor) + *rhs,
        },
    )
    .filter(|(_, value)| !value.is_zero())
}

/// The entries of `storage * factor` in canonical order.
fn scaled_entries<Idx, T, S>(storage: S, factor: T) -> impl Iterator<Item = (Idx, T)>
where
    T: Copy + Mul<Output = T> + Zero,
    S: SparseStorage<Idx, T>,
{
    storage
        .into_iter()
        .map(move |(index, value)| (index, factor * value))
        .filter(|(_, value)| !value.is_zero())
}

// MARK: Checked operations

/// Operations that report a result that does not fit in the storage.
///
/// The operators `+`, `-`, and `mul_add` panic in this case. A storage with a
/// capacity `N`, such as [`SparseArrayVecStorage`](super::SparseArrayVecStorage),
/// cannot hold more than `N` entries, and the union of the entries of two
/// vectors can have up to twice this number. The methods below return an error
/// instead of a panic, so they are the choice for code that must not panic.
impl<Idx, T, S> GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy + Zero,
    S: SparseStorage<Idx, T> + TryFromCanonicalPairs<Idx, T>,
{
    /// Adds `rhs` to `self` and returns an error if the result does not fit in
    /// the storage.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::sparse::{SparseArrayVec, SparseArrayVecStorageError};
    /// use vectors::TryFromIterator;
    ///
    /// let a = SparseArrayVec::<u32, f64, 2>::try_from_iter([(0, 1.0), (2, 1.0)]).unwrap();
    /// let b = SparseArrayVec::<u32, f64, 2>::try_from_iter([(1, 1.0), (3, 1.0)]).unwrap();
    ///
    /// assert_eq!(
    ///     a.checked_add(&b).unwrap_err(),
    ///     SparseArrayVecStorageError::StorageExceeded { excess: 1 },
    /// );
    /// ```
    ///
    /// # Errors
    ///
    /// For a [`SparseArrayVecStorage`](super::SparseArrayVecStorage), returns
    /// [`SparseArrayVecStorageError::StorageExceeded`](super::SparseArrayVecStorageError::StorageExceeded)
    /// if the sum has more entries than the capacity `N`. An entry of the sum
    /// with a zero value does not use capacity. For a
    /// [`SparseVecStorage`](super::SparseVecStorage), the error type is
    /// [`Infallible`](core::convert::Infallible), so the function never
    /// returns an error.
    pub fn checked_add(
        self,
        rhs: &Self,
    ) -> Result<Self, <S as TryFromCanonicalPairs<Idx, T>>::Error>
    where
        T: Add<Output = T>,
    {
        if rhs.is_empty() {
            return Ok(self);
        }

        S::try_from_canonical_pairs(sum_entries(&self.storage, &rhs.storage)).map(Self::from)
    }

    /// Subtracts `rhs` from `self` and returns an error if the result does not
    /// fit in the storage.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::sparse::{SparseArrayVec, SparseArrayVecStorageError, SparseVector};
    /// use vectors::TryFromIterator;
    ///
    /// let a = SparseArrayVec::<u32, f64, 2>::try_from_iter([(0, 3.0), (2, 1.0)]).unwrap();
    /// let b = SparseArrayVec::<u32, f64, 2>::try_from_iter([(0, 1.0)]).unwrap();
    ///
    /// // The difference has two entries, so it fits.
    /// let difference = a.checked_sub(&b).unwrap();
    /// assert_eq!(difference.iter().collect::<Vec<_>>(), [(0, 2.0), (2, 1.0)]);
    ///
    /// let a = SparseArrayVec::<u32, f64, 2>::try_from_iter([(0, 1.0), (2, 1.0)]).unwrap();
    /// let b = SparseArrayVec::<u32, f64, 2>::try_from_iter([(1, 1.0), (3, 1.0)]).unwrap();
    ///
    /// // The difference has four entries, but the capacity is two.
    /// assert!(matches!(
    ///     a.checked_sub(&b),
    ///     Err(SparseArrayVecStorageError::StorageExceeded { .. }),
    /// ));
    /// ```
    ///
    /// # Errors
    ///
    /// For a [`SparseArrayVecStorage`](super::SparseArrayVecStorage), returns
    /// [`SparseArrayVecStorageError::StorageExceeded`](super::SparseArrayVecStorageError::StorageExceeded)
    /// if the difference has more entries than the capacity `N`. An entry of
    /// the difference with a zero value does not use capacity. For a
    /// [`SparseVecStorage`](super::SparseVecStorage), the error type is
    /// [`Infallible`](core::convert::Infallible), so the function never
    /// returns an error.
    pub fn checked_sub(
        self,
        rhs: &Self,
    ) -> Result<Self, <S as TryFromCanonicalPairs<Idx, T>>::Error>
    where
        T: Sub<Output = T>,
    {
        if rhs.is_empty() {
            return Ok(self);
        }

        S::try_from_canonical_pairs(difference_entries(&self.storage, &rhs.storage)).map(Self::from)
    }

    /// Computes `self * factor + rhs` and returns an error if the result does
    /// not fit in the storage.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::sparse::{SparseArrayVec, SparseArrayVecStorageError, SparseVector};
    /// use vectors::TryFromIterator;
    ///
    /// let a = SparseArrayVec::<u32, f64, 2>::try_from_iter([(0, 1.0), (2, 1.0)]).unwrap();
    /// let b = SparseArrayVec::<u32, f64, 2>::try_from_iter([(0, 1.0)]).unwrap();
    ///
    /// // The result has two entries, so it fits.
    /// let result = a.clone().checked_mul_add(2.0, &b).unwrap();
    /// assert_eq!(result.iter().collect::<Vec<_>>(), [(0, 3.0), (2, 2.0)]);
    ///
    /// let b = SparseArrayVec::<u32, f64, 2>::try_from_iter([(1, 1.0), (3, 1.0)]).unwrap();
    ///
    /// // The result has four entries, but the capacity is two.
    /// assert!(matches!(
    ///     a.checked_mul_add(2.0, &b),
    ///     Err(SparseArrayVecStorageError::StorageExceeded { .. }),
    /// ));
    /// ```
    ///
    /// # Errors
    ///
    /// For a [`SparseArrayVecStorage`](super::SparseArrayVecStorage), returns
    /// [`SparseArrayVecStorageError::StorageExceeded`](super::SparseArrayVecStorageError::StorageExceeded)
    /// if the result has more entries than the capacity `N`. An entry of the
    /// result with a zero value does not use capacity. For a
    /// [`SparseVecStorage`](super::SparseVecStorage), the error type is
    /// [`Infallible`](core::convert::Infallible), so the function never
    /// returns an error.
    pub fn checked_mul_add(
        self,
        factor: T,
        rhs: &Self,
    ) -> Result<Self, <S as TryFromCanonicalPairs<Idx, T>>::Error>
    where
        T: Mul<Output = T> + Add<Output = T>,
        S: Clone,
    {
        if self.is_empty() {
            return Ok(rhs.clone());
        }

        if rhs.is_empty() {
            return S::try_from_canonical_pairs(scaled_entries(self.storage, factor))
                .map(Self::from);
        }

        S::try_from_canonical_pairs(mul_add_entries(&self.storage, factor, &rhs.storage))
            .map(Self::from)
    }
}

// MARK: Operators

/// Adds two sparse vectors.
///
/// # Panics
///
/// Panics if the storage has a fixed capacity and the result has more entries
/// than the capacity. Use [`checked_add`](GenericSparseVec::checked_add) to get
/// an error in this case.
impl<Idx, T, S> Add<&Self> for GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy + Add<Output = T> + Zero + PartialEq,
    S: SparseStorage<Idx, T> + FromCanonicalPairs<Idx, T>,
    Self: SparseVector<Index = Idx, Value = T>,
{
    type Output = GenericSparseVec<Idx, T, S>;

    fn add(self, rhs: &Self) -> Self::Output {
        if rhs.is_empty() {
            return self;
        }

        Self::Output::from(build_or_panic::<Idx, T, S>(sum_entries(
            &self.storage,
            &rhs.storage,
        )))
    }
}

/// Subtracts two sparse vectors.
///
/// # Panics
///
/// Panics if the storage has a fixed capacity and the result has more entries
/// than the capacity. Use [`checked_sub`](GenericSparseVec::checked_sub) to get
/// an error in this case.
impl<Idx, T, S> Sub<&Self> for GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy + Sub<Output = T> + Zero + PartialEq,
    S: SparseStorage<Idx, T> + FromCanonicalPairs<Idx, T>,
    Self: SparseVector<Index = Idx, Value = T>,
{
    type Output = GenericSparseVec<Idx, T, S>;

    fn sub(self, rhs: &Self) -> Self::Output {
        if rhs.is_empty() {
            return self;
        }

        Self::Output::from(build_or_panic::<Idx, T, S>(difference_entries(
            &self.storage,
            &rhs.storage,
        )))
    }
}

// MARK: Scalar multiplication

impl<Idx, T, S> Mul<T> for GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy + Mul<Output = T> + Zero + PartialEq,
    S: SparseStorage<Idx, T> + FromCanonicalPairs<Idx, T>,
    Self: SparseVector<Index = Idx, Value = T>,
{
    type Output = GenericSparseVec<Idx, T, S>;

    fn mul(self, rhs: T) -> Self::Output {
        Self::Output::from(S::from_canonical_pairs(scaled_entries(self.storage, rhs)))
    }
}

/// Scales the stored values of the vector in place.
///
/// This operator does not allocate, unless a product is zero. A product of two
/// non-zero values can be zero because of an underflow. The storage does not
/// keep zero values, so the operator then builds the storage again without
/// them.
impl<Idx, T, S> MulAssign<T> for GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy + Mul<Output = T> + Zero,
    S: SparseStorageMut<Idx, T> + FromCanonicalPairs<Idx, T>,
{
    fn mul_assign(&mut self, rhs: T) {
        let mut has_zero = false;

        for value in self.storage.values_mut() {
            *value = rhs * *value;
            has_zero |= value.is_zero();
        }

        if has_zero {
            let entries = self
                .storage
                .indices()
                .iter()
                .copied()
                .zip(self.storage.values().iter().copied())
                .filter(|(_, value)| !value.is_zero());

            self.storage = S::from_canonical_pairs(entries);
        }
    }
}

// MARK: MulAdd

/// Computes `self * a + b` for sparse vectors.
///
/// # Panics
///
/// Panics if the storage has a fixed capacity and the result has more entries
/// than the capacity. Use [`checked_mul_add`](GenericSparseVec::checked_mul_add)
/// to get an error in this case.
impl<Idx, T, S: Clone> MulAdd<T, &GenericSparseVec<Idx, T, S>> for GenericSparseVec<Idx, T, S>
where
    Idx: Index,
    T: Copy + Mul<Output = T> + Add<Output = T> + Zero + PartialEq,
    S: SparseStorage<Idx, T> + FromCanonicalPairs<Idx, T>,
    Self: SparseVector<Index = Idx, Value = T>,
{
    type Output = GenericSparseVec<Idx, T, S>;

    fn mul_add(self, a: T, b: &Self) -> Self::Output {
        if self.is_empty() {
            return b.clone();
        }

        if b.is_empty() {
            return self.mul(a);
        }

        Self::Output::from(build_or_panic::<Idx, T, S>(mul_add_entries(
            &self.storage,
            a,
            &b.storage,
        )))
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use num_traits::MulAdd;

    use crate::{
        FromIteratorLossy, TryFromIterator,
        sparse::{
            FromCanonicalPairs, GenericSparseVec, SparseArrayVec, SparseArrayVecStorage,
            SparseArrayVecStorageError, SparseStorage, SparseVec, SparseVector,
        },
    };

    type Small = SparseArrayVec<u32, f64, 2>;

    /// A storage with the capacity 2 that takes every pair from its input and
    /// keeps the first two.
    #[derive(Clone)]
    struct DrainingStorage(SparseArrayVecStorage<u32, f64, 2>);

    impl SparseStorage<u32, f64> for DrainingStorage {
        type Iter<'a>
            = <SparseArrayVecStorage<u32, f64, 2> as SparseStorage<u32, f64>>::Iter<'a>
        where
            Self: 'a;
        type IntoIter = <SparseArrayVecStorage<u32, f64, 2> as SparseStorage<u32, f64>>::IntoIter;

        fn len(&self) -> usize {
            self.0.len()
        }

        fn is_empty(&self) -> bool {
            self.0.is_empty()
        }

        fn indices(&self) -> &[u32] {
            self.0.indices()
        }

        fn values(&self) -> &[f64] {
            self.0.values()
        }

        fn iter<'a>(&'a self) -> Self::Iter<'a> {
            self.0.iter()
        }

        fn into_iter(self) -> Self::IntoIter {
            self.0.into_iter()
        }
    }

    impl FromCanonicalPairs<u32, f64> for DrainingStorage {
        fn from_canonical_pairs(iter: impl IntoIterator<Item = (u32, f64)>) -> Self {
            let pairs: Vec<(u32, f64)> = iter.into_iter().collect();

            Self(SparseArrayVecStorage::from_canonical_pairs(
                pairs.into_iter().take(2),
            ))
        }
    }

    type Draining = GenericSparseVec<u32, f64, DrainingStorage>;

    fn draining(entries: &[(u32, f64)]) -> Draining {
        let storage = SparseArrayVecStorage::try_from_iter(entries.iter().copied()).unwrap();

        Draining::from(DrainingStorage(storage))
    }

    fn draining_entries(vector: Draining) -> Vec<(u32, f64)> {
        SparseVector::into_iter(vector).collect()
    }

    /// Two vectors that fit in the capacity, whose union has four entries.
    fn disjoint_pair() -> (Small, Small) {
        let a = Small::try_from_iter([(0, 1.0), (2, 1.0)]).unwrap();
        let b = Small::try_from_iter([(1, 1.0), (3, 1.0)]).unwrap();

        (a, b)
    }

    fn vector(entries: &[(u32, f64)]) -> SparseVec<u32, f64> {
        SparseVec::from_iter_lossy(entries.iter().copied())
    }

    fn entries(vector: SparseVec<u32, f64>) -> Vec<(u32, f64)> {
        SparseVector::into_iter(vector).collect()
    }

    #[test]
    fn mul_by_zero_keeps_non_finite_products() {
        let product = entries(vector(&[(0, 2.0), (1, f64::NAN), (2, f64::INFINITY)]) * 0.0);

        assert_eq!(product.len(), 2);
        assert_eq!(product[0].0, 1);
        assert!(product[0].1.is_nan());
        assert_eq!(product[1].0, 2);
        assert!(product[1].1.is_nan());
    }

    #[test]
    fn mul_by_zero_of_finite_values_is_empty() {
        let product = vector(&[(0, 2.0), (3, -1.0)]) * 0.0;

        assert!(product.is_empty());
    }

    #[test]
    fn mul_add_with_zero_factor_keeps_non_finite_products() {
        let sum = entries(vector(&[(0, 2.0), (1, f64::NAN)]).mul_add(0.0, &vector(&[(2, 1.0)])));

        assert_eq!(sum.len(), 2);
        assert_eq!(sum[0].0, 1);
        assert!(sum[0].1.is_nan());
        assert_eq!(sum[1], (2, 1.0));
    }

    #[test]
    #[should_panic(expected = "more entries than the capacity")]
    fn add_panics_if_the_result_exceeds_the_capacity() {
        let (a, b) = disjoint_pair();

        let _ = a + &b;
    }

    #[test]
    #[should_panic(expected = "more entries than the capacity")]
    fn sub_panics_if_the_result_exceeds_the_capacity() {
        let (a, b) = disjoint_pair();

        let _ = a - &b;
    }

    #[test]
    #[should_panic(expected = "more entries than the capacity")]
    fn mul_add_panics_if_the_result_exceeds_the_capacity() {
        let (a, b) = disjoint_pair();

        let _ = a.mul_add(2.0, &b);
    }

    #[test]
    #[should_panic(expected = "more entries than the capacity")]
    fn add_panics_if_the_storage_discards_a_pair_that_it_took() {
        let _ = draining(&[(0, 1.0), (2, 1.0)]) + &draining(&[(1, 1.0)]);
    }

    #[test]
    #[should_panic(expected = "more entries than the capacity")]
    fn sub_panics_if_the_storage_discards_a_pair_that_it_took() {
        let _ = draining(&[(0, 1.0), (2, 1.0)]) - &draining(&[(1, 1.0)]);
    }

    #[test]
    #[should_panic(expected = "more entries than the capacity")]
    fn mul_add_panics_if_the_storage_discards_a_pair_that_it_took() {
        let _ = draining(&[(0, 1.0), (2, 1.0)]).mul_add(2.0, &draining(&[(1, 1.0)]));
    }

    #[test]
    fn operators_keep_every_pair_if_a_draining_storage_is_full() {
        let a = draining(&[(0, 1.0)]);
        let b = draining(&[(1, 1.0)]);

        assert_eq!(draining_entries(a.clone() + &b), [(0, 1.0), (1, 1.0)],);
        assert_eq!(draining_entries(a.clone() - &b), [(0, 1.0), (1, -1.0)],);
        assert_eq!(draining_entries(a.mul_add(2.0, &b)), [(0, 2.0), (1, 1.0)]);
    }

    #[test]
    fn add_with_a_result_that_fits_does_not_panic() {
        let a = Small::try_from_iter([(0, 1.0), (2, 1.0)]).unwrap();
        let b = Small::try_from_iter([(0, 2.0), (2, -1.0)]).unwrap();

        let sum = a + &b;

        assert_eq!(sum.len(), 1);
    }

    #[test]
    fn checked_operations_report_a_result_that_exceeds_the_capacity() {
        let (a, b) = disjoint_pair();
        let expected = SparseArrayVecStorageError::StorageExceeded { excess: 1 };

        assert_eq!(a.clone().checked_add(&b).unwrap_err(), expected);
        assert_eq!(a.clone().checked_sub(&b).unwrap_err(), expected);
        assert_eq!(a.checked_mul_add(2.0, &b).unwrap_err(), expected);
    }

    #[test]
    fn checked_operations_give_the_result_of_the_operators() {
        let a = Small::try_from_iter([(0, 1.0), (2, 3.0)]).unwrap();
        let b = Small::try_from_iter([(0, 2.0), (2, -3.0)]).unwrap();

        assert_eq!(a.clone().checked_add(&b).unwrap(), a.clone() + &b);
        assert_eq!(a.clone().checked_sub(&b).unwrap(), a.clone() - &b);
        assert_eq!(
            a.clone().checked_mul_add(2.0, &b).unwrap(),
            a.mul_add(2.0, &b),
        );
    }

    #[test]
    fn checked_operations_with_a_heap_storage_cannot_fail() {
        let a = vector(&[(0, 1.0), (2, 1.0)]);
        let b = vector(&[(1, 1.0), (3, 1.0)]);

        let sum = a.clone().checked_add(&b).unwrap();

        assert_eq!(sum.len(), 4);
        assert_eq!(a.clone().checked_sub(&b).unwrap().len(), 4);
        assert_eq!(a.checked_mul_add(2.0, &b).unwrap().len(), 4);
    }

    #[test]
    fn mul_assign_scales_the_values_in_place() {
        let mut scaled = vector(&[(0, 1.0), (3, -2.0)]);

        scaled *= 3.0;

        assert_eq!(entries(scaled), [(0, 3.0), (3, -6.0)]);
    }

    #[test]
    fn mul_assign_removes_the_values_that_underflow_to_zero() {
        let mut scaled = vector(&[(0, 1e-200), (1, 1.0), (4, 1e-200)]);

        scaled *= 1e-200;

        assert_eq!(entries(scaled), [(1, 1e-200)]);
    }

    #[test]
    fn mul_assign_with_a_zero_factor_keeps_non_finite_products() {
        let mut scaled = vector(&[(0, 2.0), (1, f64::NAN)]);

        scaled *= 0.0;

        let scaled = entries(scaled);
        assert_eq!(scaled.len(), 1);
        assert_eq!(scaled[0].0, 1);
        assert!(scaled[0].1.is_nan());
    }

    #[test]
    fn mul_assign_gives_the_result_of_mul() {
        let vector = vector(&[(0, 1.5), (2, -0.25), (9, 4.0)]);
        let mut assigned = vector.clone();

        assigned *= -2.0;

        assert_eq!(assigned, vector * -2.0);
    }
}

use num_traits::Num;

use crate::AddScaledAssign;

use super::{DenseStorage, DenseStorageMut, GenericDenseVec};

impl<T, S, S2> AddScaledAssign<T, GenericDenseVec<T, S2>> for GenericDenseVec<T, S>
where
    T: Copy + Num,
    S: DenseStorageMut<T>,
    S2: DenseStorage<T>,
{
    /// Adds `factor * rhs` to `self`, component by component.
    ///
    /// This method does not allocate memory, and it does not need the feature
    /// `alloc`.
    ///
    /// A `factor` of zero is not a special case. Thus a NaN or infinite
    /// component of `rhs` gives a NaN component in `self`.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` have different lengths. `self` does not change
    /// in this case.
    fn add_scaled_assign(&mut self, factor: T, rhs: &GenericDenseVec<T, S2>) {
        let lhs_slice = self.storage.values_mut();
        let rhs_slice = rhs.storage.values();
        assert_eq!(lhs_slice.len(), rhs_slice.len(), "dimension mismatch");

        for (lhs, rhs) in lhs_slice.iter_mut().zip(rhs_slice) {
            *lhs = *lhs + factor * *rhs;
        }
    }
}

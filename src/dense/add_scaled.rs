use num_traits::Num;

use crate::sparse::{GenericSparseVec, SparseStorage};
use crate::{AddScaledAssign, Index};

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
    /// A `factor` of zero is not a special case. Thus, if `factor` is zero, a
    /// NaN or infinite component of `rhs` gives a NaN component in `self`.
    ///
    /// # Panics
    ///
    /// Panics if `self` and `rhs` have different lengths. `self` does not change
    /// in this case.
    fn add_scaled_assign(&mut self, factor: T, rhs: &GenericDenseVec<T, S2>) {
        let lhs_slice = self.storage.values_mut();
        let rhs_slice = rhs.storage.values();
        assert_eq!(
            lhs_slice.len(),
            rhs_slice.len(),
            "dimension mismatch. Give `self` and `rhs` the same number of \
             components, for example with `DenseVec::resize`."
        );

        for (lhs, rhs) in lhs_slice.iter_mut().zip(rhs_slice) {
            *lhs = *lhs + factor * *rhs;
        }
    }
}

impl<Idx, T, S, S2> AddScaledAssign<T, GenericSparseVec<Idx, T, S2>> for GenericDenseVec<T, S>
where
    Idx: Index,
    T: Copy + Num,
    S: DenseStorageMut<T>,
    S2: SparseStorage<Idx, T>,
{
    /// Adds `factor * value` to the component of `self` at the index of each
    /// stored entry of `rhs`.
    ///
    /// The time depends on the number of stored entries of `rhs`, not on the
    /// length of `self`. This method does not allocate memory, and it does not
    /// need the feature `alloc`.
    ///
    /// Only the components at stored indices change. Thus, if `factor` is NaN
    /// or infinite, the other components keep their values. The addition of the
    /// dense equivalent of `rhs` changes them to NaN.
    ///
    /// # Panics
    ///
    /// Panics if an index of `rhs` is at or beyond the length of `self`, because
    /// the value of this entry has no component. If `rhs` is canonical, `self`
    /// does not change in this case. To accept such an index, make `self` longer
    /// before the call, for example with `DenseVec::resize`; a `DenseArrayVec`
    /// has a fixed capacity.
    ///
    /// The indices of a borrowed vector can be in an incorrect order. Then this
    /// method can change some components before it panics.
    ///
    /// Panics if the storage of `rhs` gives different numbers of indices and
    /// values. `self` does not change in this case.
    fn add_scaled_assign(&mut self, factor: T, rhs: &GenericSparseVec<Idx, T, S2>) {
        let lhs_slice = self.storage.values_mut();
        let (indices, values) = (rhs.storage.indices(), rhs.storage.values());
        assert_eq!(
            indices.len(),
            values.len(),
            "the sparse storage gives different numbers of indices and values. \
             Give one value for each index."
        );

        // The last index of a canonical vector is its largest index. This check
        // thus finds an index beyond the length before a component changes.
        if let Some(&last) = indices.last() {
            component_mut(lhs_slice, last);
        }

        for (&index, &value) in indices.iter().zip(values) {
            // The indices of a borrowed vector can be in any order, so each
            // access to the dense slice is checked.
            let lhs = component_mut(lhs_slice, index);
            *lhs = *lhs + factor * value;
        }
    }
}

/// Returns the component of `components` at the position `index`.
///
/// # Panics
///
/// Panics if `index` is at or beyond the length of `components`.
fn component_mut<T, Idx>(components: &mut [T], index: Idx) -> &mut T
where
    Idx: Index,
{
    let length = components.len();

    index
        .to_usize()
        .and_then(|position| components.get_mut(position))
        .unwrap_or_else(|| {
            panic!(
                "a sparse index is at or beyond the dense length {length}. \
                 Make the dense vector longer before the addition; a \
                 DenseArrayVec has a fixed capacity."
            )
        })
}

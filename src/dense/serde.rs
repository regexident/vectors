use serde::ser::SerializeSeq;
use serde::{Serialize, Serializer};

use crate::dense::{DenseStorage, GenericDenseVec};

// MARK: Serialize

/// A dense vector serializes as a sequence of its values, in the order of
/// the components.
///
/// The form does not depend on the storage, so each dense vector, a
/// [`DenseSlice`](super::DenseSlice) included, gives the same serialized
/// form for the same values.
impl<T, S> Serialize for GenericDenseVec<T, S>
where
    T: Serialize + Copy,
    S: DenseStorage<T>,
{
    fn serialize<Ser>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error>
    where
        Ser: Serializer,
    {
        let values = self.storage.values();

        let mut sequence = serializer.serialize_seq(Some(values.len()))?;

        for value in values {
            sequence.serialize_element(value)?;
        }

        sequence.end()
    }
}

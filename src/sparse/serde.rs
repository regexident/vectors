use serde::ser::SerializeStruct;
use serde::{Serialize, Serializer};

use crate::sparse::{GenericSparseVec, SparseStorage};

// MARK: Serialize

/// A sparse vector serializes as a structure with the fields `indices` and
/// `values`, which are sequences of equal length.
///
/// The form does not depend on the storage, so each sparse vector, a
/// [`SparseSlice`](super::SparseSlice) included, gives the same serialized
/// form for the same stored entries.
impl<Idx, T, S> Serialize for GenericSparseVec<Idx, T, S>
where
    Idx: Serialize + Copy,
    T: Serialize + Copy,
    S: SparseStorage<Idx, T>,
{
    fn serialize<Ser>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error>
    where
        Ser: Serializer,
    {
        let indices = self.storage.indices();
        let values = self.storage.values();

        let mut structure = serializer.serialize_struct("SparseVec", 2)?;

        structure.serialize_field("indices", indices)?;
        structure.serialize_field("values", values)?;

        structure.end()
    }
}

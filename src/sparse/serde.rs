use core::fmt;
use core::marker::PhantomData;

use arrayvec::ArrayVec;
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::TryFromIterator;
use crate::sparse::{
    GenericSparseVec, SparseArrayVecStorage, SparseArrayVecStorageError, SparseSliceStorageError,
    SparseStorage,
};
#[cfg(feature = "alloc")]
use crate::sparse::{SparseVecStorage, SparseVecStorageError, check_order};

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

// MARK: Deserialize

/// A sparse vector deserializes from a structure with the fields `indices` and
/// `values`.
///
/// The storage `S` creates the vector from the two sequences. The deserializer
/// accepts a structure with field names and a sequence of the two fields, so
/// it accepts each format, with or without field names, and the fields can
/// come in any order.
///
/// The deserializer checks the input before it creates the vector. The two
/// sequences must have the same length, and the indices must be strictly
/// increasing. These checks include the entries with a zero value. The
/// deserializer removes the entries with a zero value, as
/// [`TryFromIterator`] does. A storage with a fixed
/// capacity returns an error if the input has more entries than the capacity,
/// also when some of the entries have a zero value: the input is not stored
/// in the vector before the check, so the zeros count toward the capacity.
///
/// The deserializer reads the sequences one element at a time into buffers
/// of the storage `S`. It never asks for memory for more elements than it has
/// received, so a number of elements that the input states does not cause a
/// reservation of memory.
impl<'de, Idx, T, S> Deserialize<'de> for GenericSparseVec<Idx, T, S>
where
    S: FromSparseFields<'de, Index = Idx, Value = T>,
{
    fn deserialize<De>(deserializer: De) -> Result<Self, De::Error>
    where
        De: Deserializer<'de>,
    {
        let fields = SparseFields::<S::Indices, S::Values>::deserialize(deserializer)?;

        S::from_fields(fields.indices, fields.values).map(GenericSparseVec::from)
    }
}

/// The two fields of the serialized form of a sparse vector.
///
/// The derived implementation accepts a structure with field names and a
/// sequence of the two fields. It reads the fields in any order and returns
/// an error for a missing field.
#[derive(Deserialize)]
#[serde(rename = "SparseVec")]
struct SparseFields<Indices, Values> {
    indices: Indices,
    values: Values,
}

/// Creates a sparse storage from the two fields of the serialized form.
///
/// The containers of the fields depend on the storage. A storage with a fixed
/// capacity reads the sequences into [`ArrayVec`] buffers, so it never holds
/// more entries than the capacity, also while it reads the input.
///
/// This trait is not part of the public API.
pub(crate) trait FromSparseFields<'de>: Sized {
    /// The index type of the sparse vector.
    type Index: Deserialize<'de>;
    /// The value type of the sparse vector.
    type Value: Deserialize<'de>;
    /// The container of the field `indices`.
    type Indices: Deserialize<'de>;
    /// The container of the field `values`.
    type Values: Deserialize<'de>;

    /// Creates the storage from the two fields after a check of the input.
    ///
    /// # Errors
    ///
    /// Returns an error if the fields have different lengths, or if the
    /// indices are not strictly increasing. A storage with a fixed capacity
    /// also returns an error if the input has more entries than the capacity.
    fn from_fields<Error>(indices: Self::Indices, values: Self::Values) -> Result<Self, Error>
    where
        Error: de::Error;
}

/// Checks that the two fields of the serialized form have the same length.
fn check_lengths<Error>(indices: usize, values: usize) -> Result<(), Error>
where
    Error: de::Error,
{
    if indices != values {
        return Err(Error::custom(SparseSliceStorageError::LengthMismatch {
            indices,
            values,
        }));
    }

    Ok(())
}

#[cfg(feature = "alloc")]
impl<'de, Idx, T> FromSparseFields<'de> for SparseVecStorage<Idx, T>
where
    Idx: Deserialize<'de> + Ord + Copy + fmt::Display,
    T: Deserialize<'de> + num_traits::Zero,
{
    type Index = Idx;
    type Value = T;
    type Indices = Unbounded<Idx>;
    type Values = Unbounded<T>;

    fn from_fields<Error>(indices: Unbounded<Idx>, values: Unbounded<T>) -> Result<Self, Error>
    where
        Error: de::Error,
    {
        check_lengths(indices.items.len(), values.items.len())?;

        // The buffers already hold all entries. The function checks the order and
        // removes the zero values in place, so it does not copy the entries into
        // new buffers.
        let (mut indices, mut values) = (indices.items, values.items);
        let mut previous = None;
        let mut kept = 0;

        for position in 0..indices.len() {
            check_order(&mut previous, indices[position])
                .map_err(|error| Error::custom(SparseVecStorageError::from(error)))?;

            if values[position].is_zero() {
                continue;
            }

            indices.swap(kept, position);
            values.swap(kept, position);
            kept += 1;
        }

        indices.truncate(kept);
        values.truncate(kept);
        indices.shrink_to_fit();
        values.shrink_to_fit();

        Ok(Self::from_buffers(indices, values))
    }
}

impl<'de, Idx, T, const N: usize> FromSparseFields<'de> for SparseArrayVecStorage<Idx, T, N>
where
    Idx: Deserialize<'de> + Ord + Copy + fmt::Display,
    T: Deserialize<'de> + num_traits::Zero,
{
    type Index = Idx;
    type Value = T;
    type Indices = Bounded<Idx, Idx, N>;
    type Values = Bounded<T, Idx, N>;

    fn from_fields<Error>(
        indices: Bounded<Idx, Idx, N>,
        values: Bounded<T, Idx, N>,
    ) -> Result<Self, Error>
    where
        Error: de::Error,
    {
        check_lengths(indices.items.len(), values.items.len())?;

        Self::try_from_iter(indices.items.into_iter().zip(values.items)).map_err(Error::custom)
    }
}

/// A sequence with any number of items, in a [`Vec`].
///
/// The deserializer reads one item at a time and pushes it into a new `Vec`.
/// It does not use a length that the input states to reserve memory, so the
/// memory of the vector grows with the items that the input actually
/// contains.
#[cfg(feature = "alloc")]
pub(crate) struct Unbounded<Item> {
    items: Vec<Item>,
}

#[cfg(feature = "alloc")]
impl<'de, Item> Deserialize<'de> for Unbounded<Item>
where
    Item: Deserialize<'de>,
{
    fn deserialize<De>(deserializer: De) -> Result<Self, De::Error>
    where
        De: Deserializer<'de>,
    {
        deserializer.deserialize_seq(UnboundedVisitor(PhantomData))
    }
}

#[cfg(feature = "alloc")]
struct UnboundedVisitor<Item>(PhantomData<fn() -> Item>);

#[cfg(feature = "alloc")]
impl<'de, Item> Visitor<'de> for UnboundedVisitor<Item>
where
    Item: Deserialize<'de>,
{
    type Value = Unbounded<Item>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a sequence of items")
    }

    fn visit_seq<Access>(self, mut access: Access) -> Result<Self::Value, Access::Error>
    where
        Access: SeqAccess<'de>,
    {
        let mut items = Vec::new();

        while let Some(item) = access.next_element::<Item>()? {
            items.push(item);
        }

        Ok(Unbounded { items })
    }
}

/// A sequence that holds at most `N` items.
///
/// The deserializer reads one item at a time into an [`ArrayVec`]. It returns
/// an error when the next item does not fit, and it does not read the items
/// after that item. Thus the input never makes the buffer hold more items
/// than `N`. The parameter `Idx` is the index type of the vector, which the
/// error value `SparseArrayVecStorageError` needs.
pub(crate) struct Bounded<Item, Idx, const N: usize> {
    items: ArrayVec<Item, N>,
    _index: PhantomData<fn() -> Idx>,
}

impl<'de, Item, Idx, const N: usize> Deserialize<'de> for Bounded<Item, Idx, N>
where
    Item: Deserialize<'de>,
    Idx: fmt::Display,
{
    fn deserialize<De>(deserializer: De) -> Result<Self, De::Error>
    where
        De: Deserializer<'de>,
    {
        deserializer.deserialize_seq(BoundedVisitor(PhantomData))
    }
}

struct BoundedVisitor<Item, Idx, const N: usize>(PhantomData<fn() -> (Item, Idx)>);

impl<'de, Item, Idx, const N: usize> Visitor<'de> for BoundedVisitor<Item, Idx, N>
where
    Item: Deserialize<'de>,
    Idx: fmt::Display,
{
    type Value = Bounded<Item, Idx, N>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        write!(formatter, "a sequence of at most {N} items")
    }

    fn visit_seq<Access>(self, mut access: Access) -> Result<Self::Value, Access::Error>
    where
        Access: SeqAccess<'de>,
    {
        let mut items = ArrayVec::<Item, N>::new();

        while let Some(item) = access.next_element::<Item>()? {
            if items.is_full() {
                return Err(de::Error::custom(
                    SparseArrayVecStorageError::<Idx>::StorageExceeded { excess: 1 },
                ));
            }

            items.push(item);
        }

        Ok(Bounded {
            items,
            _index: PhantomData,
        })
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use crate::sparse::{SparseVec, SparseVector};

    fn text(indices: &[u32], values: &[f32]) -> String {
        format!(
            r#"{{"indices":{},"values":{}}}"#,
            serde_json::to_string(indices).unwrap(),
            serde_json::to_string(values).unwrap(),
        )
    }

    #[test]
    fn deserialized_vec_storage_keeps_no_unused_capacity() {
        let indices: Vec<u32> = (0..1025).collect();
        let values = vec![1.5_f32; 1025];

        let vector: SparseVec<u32, f32> = serde_json::from_str(&text(&indices, &values)).unwrap();

        assert_eq!(vector.len(), 1025);
        assert_eq!(vector.storage.capacities(), (1025, 1025));
    }

    #[test]
    fn deserialized_vec_storage_drops_zero_values_without_unused_capacity() {
        let indices: Vec<u32> = (0..1025).collect();
        let values: Vec<f32> = (0..1025)
            .map(|index| if index % 5 == 0 { 2.0 } else { 0.0 })
            .collect();

        let vector: SparseVec<u32, f32> = serde_json::from_str(&text(&indices, &values)).unwrap();

        assert_eq!(vector.len(), 205);
        assert_eq!(vector.storage.capacities(), (205, 205));
        assert_eq!(vector.indices()[..3], [0, 5, 10]);
        assert_eq!(vector.values()[..3], [2.0, 2.0, 2.0]);
    }

    #[test]
    fn deserialized_vec_storage_reports_a_zero_value_with_an_unsorted_index() {
        let error =
            serde_json::from_str::<SparseVec<u32, f32>>(&text(&[4, 2], &[0.0, 1.0])).unwrap_err();

        assert!(error.to_string().contains("unsorted"), "{error}");
    }
}

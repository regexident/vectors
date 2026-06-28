#[cfg(feature = "alloc")]
use core::fmt;
#[cfg(feature = "alloc")]
use core::marker::PhantomData;

use serde::de::{self, Deserialize, Deserializer};
#[cfg(feature = "alloc")]
use serde::de::{SeqAccess, Visitor};
use serde::ser::SerializeStruct;
use serde::{Serialize, Serializer};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::TryFromIterator;
#[cfg(feature = "alloc")]
use crate::sparse::SparseSliceStorageError;
#[cfg(feature = "alloc")]
use crate::sparse::SparseVecStorage;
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
/// [`TryFromIterator`] does.
///
/// The deserializer reads the sequences one element at a time. It never asks
/// for memory for more elements than it has received, so a number of elements
/// that the input states does not cause a reservation of memory.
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
#[derive(serde::Deserialize)]
#[serde(rename = "SparseVec")]
struct SparseFields<Indices, Values> {
    indices: Indices,
    values: Values,
}

/// Creates a sparse storage from the two fields of the serialized form.
///
/// The containers of the fields depend on the storage.
///
/// This trait is not part of the public API.
pub trait FromSparseFields<'de>: Sized {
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
    /// indices are not strictly increasing.
    fn from_fields<Error>(indices: Self::Indices, values: Self::Values) -> Result<Self, Error>
    where
        Error: de::Error;
}

/// Checks that the two fields of the serialized form have the same length.
#[cfg(feature = "alloc")]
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
pub struct Unbounded<Item> {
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

use core::fmt;
use core::marker::PhantomData;

use arrayvec::ArrayVec;
use serde::de::{self, Deserialize, Deserializer, SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Serialize, Serializer};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::dense::DenseVecStorage;
use crate::dense::{
    DenseArrayVecStorage, DenseArrayVecStorageError, DenseStorage, GenericDenseVec,
};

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

// MARK: Deserialize

/// A dense vector deserializes from a sequence of values.
///
/// The storage `S` creates the vector from the values. An input that is not
/// a sequence of values causes an error, and so does an input with more
/// values than a storage with a fixed capacity holds.
///
/// The deserializer reads one value at a time and gives it to `S`. When `S`
/// holds no more values, the deserializer stops. Thus it does not read the
/// values after the first value that does not fit. The deserializer also
/// never asks for memory for more values than it has received, so a number
/// of values that the input states does not cause a reservation of memory.
impl<'de, T, S> Deserialize<'de> for GenericDenseVec<T, S>
where
    T: Deserialize<'de>,
    S: FromSequence<'de, Value = T>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(DenseVisitor(PhantomData))
    }
}

/// Creates a dense storage from a sequence of values.
///
/// This trait exists because a sequence gives its values one at a time, and
/// a storage with a fixed capacity must stop at the first value that does
/// not fit. It is not part of the public API.
pub(crate) trait FromSequence<'de>: Sized {
    /// The value type of the sequence.
    type Value: Deserialize<'de>;

    /// Reads the values of the sequence into a new storage.
    fn from_sequence<Error, Access>(access: Access) -> Result<Self, Error>
    where
        Error: de::Error,
        Access: SeqAccess<'de, Error = Error>;
}

struct DenseVisitor<T, S>(PhantomData<fn() -> (T, S)>);

impl<'de, T, S> Visitor<'de> for DenseVisitor<T, S>
where
    T: Deserialize<'de>,
    S: FromSequence<'de, Value = T>,
{
    type Value = GenericDenseVec<T, S>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a sequence of dense vector values")
    }

    fn visit_seq<Access>(self, access: Access) -> Result<Self::Value, Access::Error>
    where
        Access: SeqAccess<'de>,
    {
        S::from_sequence(access).map(GenericDenseVec::from)
    }
}

#[cfg(feature = "alloc")]
impl<'de, T> FromSequence<'de> for DenseVecStorage<T>
where
    T: Deserialize<'de>,
{
    type Value = T;

    fn from_sequence<Error, Access>(mut access: Access) -> Result<Self, Error>
    where
        Error: de::Error,
        Access: SeqAccess<'de, Error = Error>,
    {
        let mut values: Vec<T> = Vec::new();

        while let Some(value) = access.next_element()? {
            values.push(value);
        }

        Ok(Self::from(values))
    }
}

impl<'de, T, const N: usize> FromSequence<'de> for DenseArrayVecStorage<T, N>
where
    T: Deserialize<'de>,
{
    type Value = T;

    fn from_sequence<Error, Access>(mut access: Access) -> Result<Self, Error>
    where
        Error: de::Error,
        Access: SeqAccess<'de, Error = Error>,
    {
        let mut values = ArrayVec::<T, N>::new();

        while let Some(value) = access.next_element()? {
            if values.is_full() {
                return Err(Error::custom(DenseArrayVecStorageError::StorageExceeded {
                    excess: 1,
                }));
            }

            values.push(value);
        }

        Ok(Self::from(values))
    }
}

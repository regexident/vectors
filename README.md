# vectors

[![CI](https://github.com/Regexident/vectors/actions/workflows/rust.yml/badge.svg)](https://github.com/Regexident/vectors/actions/workflows/rust.yml)
[![Version](https://img.shields.io/crates/v/vectors.svg?style=flat-square)](https://crates.io/crates/vectors/)
[![License](https://img.shields.io/crates/l/vectors.svg?style=flat-square)](https://crates.io/crates/vectors/)

Sparse & dense vectors for use in high dimensional vector spaces.

## Usage

`DenseVec` stores each component of a vector. `SparseVec` stores only the non-zero entries, as pairs of an index and a value. The trait `Dot` gives the dot product. The trait `Distance` gives the squared distance and the Euclidean distance.

`dot`, `squared_distance`, and `distance` accept two dense vectors, two sparse vectors, or one of each in either order.

The two vectors can use different storages, for example a `Vec` and a slice, or two different capacities `N`. Their element types must be the same, and two sparse vectors must also have the same index type.

Two dense vectors must have the same length. If the lengths differ, these methods panic.

In a product or a distance of a dense vector and a sparse vector, the dense vector is zero beyond its length. Thus `dot` ignores each entry with an index at or beyond that length, but `squared_distance` adds the square of its value. The time of `dot` depends on the number of stored entries, not on the length. The time of `squared_distance` depends on both.

```rust
use vectors::dense::DenseVec;
use vectors::sparse::SparseVec;
use vectors::{Distance, Dot, TryFromIterator};

// Dense vectors (heap-allocated)
let dense_1: DenseVec<f64> = DenseVec::try_from_iter([2.0, 0.0, 3.0, 0.0]).unwrap();
let dense_2: DenseVec<f64> = DenseVec::try_from_iter([2.0, 0.0, 0.0, 4.0]).unwrap();

assert!((dense_1.dot(&dense_2) - 4.0).abs() < 1e-10);
assert!((dense_1.squared_distance(&dense_2) - 25.0).abs() < 1e-10);
assert!((dense_1.distance(&dense_2) - 5.0).abs() < 1e-10);

// Sparse vectors (heap-allocated) with the same components
let sparse_1: SparseVec<usize, f64> = SparseVec::try_from_iter([(0, 2.0), (2, 3.0)]).unwrap();
let sparse_2: SparseVec<usize, f64> = SparseVec::try_from_iter([(0, 2.0), (3, 4.0)]).unwrap();

assert!((sparse_1.dot(&sparse_2) - 4.0).abs() < 1e-10);
assert!((sparse_1.squared_distance(&sparse_2) - 25.0).abs() < 1e-10);
assert!((sparse_1.distance(&sparse_2) - 5.0).abs() < 1e-10);

// One dense vector and one sparse vector
assert!((dense_1.dot(&sparse_2) - 4.0).abs() < 1e-10);
assert!((sparse_2.dot(&dense_1) - 4.0).abs() < 1e-10);
assert!((dense_1.squared_distance(&sparse_2) - 25.0).abs() < 1e-10);
assert!((dense_1.distance(&sparse_2) - 5.0).abs() < 1e-10);
assert!((sparse_2.squared_distance(&dense_1) - 25.0).abs() < 1e-10);
assert!((sparse_2.distance(&dense_1) - 5.0).abs() < 1e-10);
```

## Borrowed dense vectors

`DenseSlice` borrows a slice as its components. It gives read access only, and it does not need the feature `alloc`.

- `DenseSlice::from_slice` creates a vector from a slice. It is a `const fn`, so a `static` item can contain the vector.
- `as_slice` borrows any dense vector as a `DenseSlice`, without a copy.
- `to_vec` copies a `DenseSlice` into a `DenseVec`. It requires the feature `alloc`.

```rust
use vectors::dense::{DenseArrayVec, DenseSlice, DenseVec, DenseVector};
use vectors::{Dot, TryFromIterator};

// A `static` item can hold a model, for example in flash memory
static WEIGHTS: DenseSlice<'static, f32> = DenseSlice::from_slice(&[0.5, -1.0, 2.0]);

let query: DenseArrayVec<f32, 3> = DenseArrayVec::try_from_iter([1.0, 0.0, 1.0]).unwrap();
assert!((WEIGHTS.dot(&query) - 2.5).abs() < 1e-6);

// One buffer can hold many vectors
let buffer: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
let first = DenseSlice::from_slice(&buffer[..2]);
let second = DenseSlice::from_slice(&buffer[2..]);
assert!((first.dot(&second) - 11.0).abs() < 1e-10);

// `to_vec` copies the components into a `DenseVec`
let owned: DenseVec<f64> = second.to_vec();
assert_eq!(owned.values(), [3.0, 4.0]);
```

## Constructing sparse vectors

A sparse vector holds its entries in strictly increasing order of the indices. An owned sparse vector holds no zero values, but a borrowed sparse vector can hold them. The constructors of an owned sparse vector handle their input differently:

- `try_from_iter` expects sorted input with unique indices. It returns an error if an index is out of order or occurs twice. This also applies to an entry with a zero value. It removes the zero values from correct input.
- `from_iter_lossy` accepts input in any order. It sorts the entries and removes the zero values. If an index occurs more than once, it keeps the last value of the index in the input. A zero value in this last entry removes the index.
- `from_canonical_pairs` creates the storage of a sparse vector and trusts the caller. The caller must give strictly increasing indices and no zero values. Only debug builds check the order. No build checks for zero values. A storage with a fixed capacity `N` discards the entries after the first `N` without an error.

```rust
use vectors::sparse::{
    FromCanonicalPairs, SparseVec, SparseVecStorage, SparseVecStorageError, SparseVector,
};
use vectors::{FromIteratorLossy, TryFromIterator};

// Sorted input. The zero value at index 2 is removed.
let v: SparseVec<usize, f64> =
    SparseVec::try_from_iter([(0, 1.0), (2, 0.0), (5, 4.0)]).unwrap();
assert_eq!(v.iter().collect::<Vec<_>>(), [(0, 1.0), (5, 4.0)]);

// Unsorted input is an error.
let error = SparseVec::<usize, f64>::try_from_iter([(5, 4.0), (0, 1.0)]).unwrap_err();
assert_eq!(error, SparseVecStorageError::UnsortedIndices { index: 0 });

// A duplicate index is an error.
let error = SparseVec::<usize, f64>::try_from_iter([(2, 1.0), (2, 3.0)]).unwrap_err();
assert_eq!(error, SparseVecStorageError::DuplicateIndices { index: 2 });

// Input in any order. The zero value at index 1 is removed.
let v: SparseVec<usize, f64> = SparseVec::from_iter_lossy([(5, 4.0), (1, 0.0), (0, 1.0)]);
assert_eq!(v.iter().collect::<Vec<_>>(), [(0, 1.0), (5, 4.0)]);

// Trusted input: the caller guarantees the order and gives no zero values
let storage = SparseVecStorage::from_canonical_pairs([(0, 1.0), (2, 3.0)]);
let v: SparseVec<usize, f64> = SparseVec::from(storage);
assert_eq!(v.iter().collect::<Vec<_>>(), [(0, 1.0), (2, 3.0)]);
```

## Sparse arithmetic with a fixed capacity

The operators `+`, `-`, and `mul_add` of two sparse vectors give a vector with the entries of both operands. The union of the entries of two vectors that each fit in a capacity `N` can have up to `2 * N` entries. If the result does not fit in the storage, the operators panic. The methods `checked_add`, `checked_sub`, and `checked_mul_add` return an error instead. The storage `SparseVecStorage` can hold any number of entries, so it never reports an error.

```rust
use vectors::TryFromIterator;
use vectors::sparse::{SparseArrayVec, SparseArrayVecStorageError};

let a = SparseArrayVec::<u32, f64, 2>::try_from_iter([(0, 1.0), (2, 1.0)]).unwrap();
let b = SparseArrayVec::<u32, f64, 2>::try_from_iter([(1, 1.0), (3, 1.0)]).unwrap();

// The sum has four entries, but the capacity is two.
let error = a.checked_add(&b).unwrap_err();
assert_eq!(error, SparseArrayVecStorageError::StorageExceeded { excess: 1 });
```

## Borrowed sparse vectors

`SparseSlice` borrows a slice of indices and a slice of values. It gives read access only, and it does not need the feature `alloc`. The arithmetic operators do not accept it.

- `SparseSlice::try_from_slices` checks the input. It returns an error if the slices have different lengths, or if the indices are not strictly increasing.
- `SparseSlice::from_canonical_slices` trusts the caller to give strictly increasing indices, and it panics if the lengths are different. It is a `const fn`, so a `static` item can contain the vector. An incorrect order can cause incorrect results or a panic.
- `as_slice` borrows any sparse vector as a `SparseSlice`, without a copy and without a check of the order.
- `to_vec` copies a `SparseSlice` into a `SparseVec` without the zero values. It requires the feature `alloc`. In a debug build, it panics if the indices of the other values are not strictly increasing.

A `SparseSlice` can contain stored zeros, and `len` includes them.

`dot`, `squared_distance`, and `distance` accept a `SparseSlice` with another sparse vector, or with a dense vector in either order.

```rust
use vectors::dense::DenseSlice;
use vectors::sparse::{SparseSlice, SparseSliceStorageError, SparseVec, SparseVector};
use vectors::{Distance, Dot};

static WEIGHTS: DenseSlice<'static, f32> = DenseSlice::from_slice(&[0.5, -1.0, 2.0]);
static FEATURES: SparseSlice<'static, u16, f32> =
    SparseSlice::from_canonical_slices(&[0, 2], &[1.0, 3.0]);

assert!((FEATURES.dot(&WEIGHTS) - 6.5).abs() < 1e-6);
assert!((WEIGHTS.squared_distance(&FEATURES) - 2.25).abs() < 1e-6);

// The checked constructor finds an index that is out of order
let indices: [u16; 3] = [2, 7, 4];
let values: [f32; 3] = [1.0, 2.0, 3.0];
let error = SparseSlice::try_from_slices(&indices, &values).unwrap_err();
assert_eq!(error, SparseSliceStorageError::UnsortedIndices { position: 2 });

// A part of a buffer can be a vector
let first = SparseSlice::try_from_slices(&indices[..2], &values[..2]).unwrap();
assert!((first.dot(&FEATURES) - 3.0).abs() < 1e-6);

// `to_vec` copies the entries that are not zero, and `as_slice` borrows them
let owned: SparseVec<u16, f32> = SparseSlice::from_canonical_slices(&[2, 7], &[1.0, 0.0]).to_vec();
assert_eq!(owned.indices(), [2]);
assert!((owned.as_slice().dot(&FEATURES) - 3.0).abs() < 1e-6);
```

## Scaled addition

The trait `AddScaledAssign` changes a dense vector in place. The call `weights.add_scaled_assign(factor, &example)` computes `weights = weights + factor * example`. `weights` is a `DenseVec` or a `DenseArrayVec`. `example` is a dense or sparse vector with each storage, for example a `SparseSlice`. It must have the same element type as `weights`.

If `example` is sparse, only the components at its stored indices change. The time depends on the number of stored entries, not on the length of `weights`. An index at or beyond that length causes a panic, because the value has no component. To accept such an index, first make `weights` longer, for example with `DenseVec::resize`; a `DenseArrayVec` has a fixed capacity. If `example` is dense, the two vectors must have the same length, or the method panics.

This operation is different from `mul_add_assign`, which computes `self = self * a + b`.

```rust
use vectors::dense::{DenseVec, DenseVector};
use vectors::sparse::SparseSlice;
use vectors::{AddScaledAssign, TryFromIterator};

let mut weights: DenseVec<f64> = DenseVec::try_from_iter([0.5, -1.0, 2.0]).unwrap();
let example = SparseSlice::from_canonical_slices(&[0_u32, 4], &[1.0, 2.0]);

// The example has the index 4, so the weight vector needs 5 components
weights.resize(5, 0.0);
weights.add_scaled_assign(0.5, &example);
assert_eq!(weights.values(), [1.0, -1.0, 2.0, 0.0, 1.0]);
```

## Custom index types

The index type of a sparse vector must implement the trait `vectors::Index`. The crate implements this trait for `u8`, `u16`, `u32`, `u64`, and `usize`.

You can implement `Index` for your own type. The type must also implement `Copy`, `Ord`, `AddAssign`, `vectors::FromUsize` (both `from_usize` and `try_from_usize`), `vectors::ToUsize`, and the traits `Zero` and `One` of the crate [`num-traits`](https://crates.io/crates/num-traits). These two traits also require `Add` and `Mul`.

```rust
use vectors::sparse::{SparseVec, SparseVector};
use vectors::TryFromIterator;

// `u32` indices. The index type is the first parameter of `SparseVec`.
let v: SparseVec<u32, f64> =
    SparseVec::try_from_iter([(0, 1.0), (4_000_000_000, 3.0)]).unwrap();
assert_eq!(v.indices(), [0, 4_000_000_000]);
```

## Stack-allocated variants

`DenseArrayVec` and `SparseArrayVec` store their data inline, with a fixed capacity `N`. They do not need the feature `alloc`.

- `try_from_iter` returns an error if the input does not fit. In a sparse vector, zero values do not use capacity.
- `from_iter_lossy` keeps the first `N` items of the input and discards the other items. A sparse vector then sorts these items and removes zero values and duplicate indices. Thus it can hold fewer than `N` entries, even if the discarded items had non-zero values.

```rust
use vectors::dense::{DenseArrayVec, DenseArrayVecStorageError, DenseVector};
use vectors::sparse::{SparseArrayVec, SparseArrayVecStorageError, SparseVector};
use vectors::{FromIteratorLossy, TryFromIterator};

// Dense vector with capacity 4
let v: DenseArrayVec<f64, 4> = DenseArrayVec::try_from_iter([1.0, 2.0, 3.0, 4.0]).unwrap();
assert_eq!(v.values(), [1.0, 2.0, 3.0, 4.0]);

let result = DenseArrayVec::<f64, 4>::try_from_iter([1.0, 2.0, 3.0, 4.0, 5.0]);
assert!(matches!(
    result,
    Err(DenseArrayVecStorageError::StorageExceeded { excess: 1 })
));

// Sparse vector with capacity 2. The zero value does not use capacity.
let v: SparseArrayVec<usize, f64, 2> =
    SparseArrayVec::try_from_iter([(0, 1.0), (1, 0.0), (2, 3.0)]).unwrap();
assert_eq!(v.iter().collect::<Vec<_>>(), [(0, 1.0), (2, 3.0)]);

let error = SparseArrayVec::<usize, f64, 2>::try_from_iter([(0, 1.0), (1, 2.0), (2, 3.0)])
    .unwrap_err();
assert_eq!(error, SparseArrayVecStorageError::StorageExceeded { excess: 1 });

// Only the first two items are read. One of them is zero.
let v: SparseArrayVec<usize, f64, 2> =
    SparseArrayVec::from_iter_lossy([(5, 4.0), (1, 0.0), (0, 1.0)]);
assert_eq!(v.iter().collect::<Vec<_>>(), [(5, 4.0)]);
```

## Serialization

The optional feature `serde` makes each vector implement `serde::Serialize`, and each owned vector implement `serde::Deserialize`. A `SparseSlice` implements `serde::Serialize` only, and a serialized `SparseSlice` can be read as a `SparseVec`. The feature is not on by default, and it does not need `std`. It does not need `alloc` for the types with a fixed capacity.

A dense vector serializes as a sequence of its values. A sparse vector serializes as a structure with the fields `indices` and `values`, which are sequences of equal length. The form does not depend on the storage, so a `SparseSlice` gives the same serialized form as a `SparseVec` with the same stored entries. A change to this form is a breaking change.

A sparse vector with the entries `(1, 0.5)` and `(4, -2.0)` has this form in JSON:

```json
{"indices":[1,4],"values":[0.5,-2.0]}
```

The deserializer of a sparse vector checks the input. It returns an error if the lengths are different, if the indices are not strictly increasing, or if an index occurs twice. An entry with a zero value can cause the last two errors. The deserializer removes the entries with a zero value. For a vector with a fixed capacity `N`, all entries count toward `N`, including the entries with a zero value. A format without field names, such as `postcard`, is accepted, and the fields of a structure can come in any order.

## Feature flags

| Feature | Default           | Description |
|---------|-------------------|-------------|
| `std`   | yes               | Enables the standard library and the feature `alloc`. Without `std`, the crate is `no_std`. |
| `alloc` | yes (through `std`) | Enables the `Vec`-backed types, such as `DenseVec` and `SparseVec`. |
| `libm`  | no                | Provides `Distance::distance` without `std`, through the crate `libm`. |
| `serde` | no                | Enables serialization of vectors through the crate `serde`. |

## License

Licensed under the [**MPL-2.0**](https://www.tldrlegal.com/l/mpl-2.0).

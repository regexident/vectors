# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Please make sure to add your changes to the appropriate categories:

- `Added`: for new functionality
- `Changed`: for changes in existing functionality
- `Deprecated`: for soon-to-be removed functionality
- `Removed`: for removed functionality
- `Fixed`: for fixed bugs
- `Performance`: for performance-relevant changes
- `Security`: for security-relevant changes
- `Other`: for everything else

## [Unreleased]

### Added

- n/a

### Changed

- n/a

### Deprecated

- n/a

### Removed

- n/a

### Fixed

- n/a

### Performance

- n/a

### Security

- n/a

### Other

- n/a

## [0.6.0] - 2026-12-19

### Added

- Add `TryFromCanonicalPairs`, a fallible form of `FromCanonicalPairs` that returns an error if the storage cannot hold all pairs. The storages `SparseVecStorage` and `SparseArrayVecStorage` implement it.
- Add `checked_add`, `checked_sub`, and `checked_mul_add` for sparse vectors. They return an error if the result does not fit in the storage. The result always fits in a `SparseVec`.
- Add `MulAssign<T>` for `SparseVec` and `SparseArrayVec`. It scales the stored values in place and does not allocate, unless a product is zero.
- Add `FromUsize::try_from_usize`, which returns `None` if the index type cannot represent the value.

### Changed

- Breaking: the sparse `Add` and `Sub` take the right operand as `&Self`, as the dense operators and the sparse `MulAdd` do. Write `a + &b` in place of `a + b`.
- Breaking: `FromUsize` has the new required method `try_from_usize`. A custom index type must implement it.
- Breaking: the function `sparse::util::canonicalize_entries` takes a slice of scratch positions, which makes the order of equal indices known without an allocator.
- Breaking: `from_iter_lossy` of the sparse storages keeps the last value of an index in the input. A zero value in this last entry removes the index. In earlier versions, the kept value was not specified.
- Breaking: `try_from_iter` of `DenseArrayVecStorage` and `SparseArrayVecStorage` stops at the first item that does not fit. It does not read the items after it, so it ends for an iterator that has no end. In earlier versions, such a call did not return, or it panicked. The `excess` field of `DenseArrayVecStorageError::StorageExceeded` and `SparseArrayVecStorageError::StorageExceeded` is therefore a lower bound of the number of items that did not fit, and the message says "at least". In earlier versions, `excess` was the exact number.
- Breaking: remove the trait `Value`. The mixed `dot` of a dense and a sparse vector accepts every value type that is `Copy + Num`, as the other `dot` implementations do. In earlier versions, only `f32` and `f64` implemented `Value`.
- Breaking: `DenseVecStorageError` and `SparseVecStorageError` exist only with the feature `alloc`, as the storages that use them do.
- The dense `dot` and `squared_distance`, and the mixed `squared_distance`, add the terms to eight accumulators and then add the accumulators in a fixed order. A floating-point result can differ from earlier versions in the last bits. The result is the same for every storage.
- `SparseSliceIter::new` is public, as the constructors of the other storage iterators are.

### Deprecated

- n/a

### Removed

- n/a

### Fixed

- The iterators of the dense and sparse storages forward `size_hint`, so their `ExactSizeIterator` implementations follow the contract of that trait.
- The sparse `TryFromIterator` of `SparseVecStorage` reserves the lower bound of the size hint, as `Vec::from_iter` does. An iterator with a large upper bound no longer panics with `capacity overflow`. If most of the reserved memory holds no entry, because the entries have a zero value, the storage releases it.
- The sparse `Mul` and `MulAdd` do not skip the products of the stored values for a zero factor. A stored NaN or infinity now gives NaN, as the dense operators do.
- The sparse `Add`, `Sub`, and `MulAdd` of a `SparseArrayVec` panic if the result has more entries than the capacity. In earlier versions, they silently dropped the entries with the largest indices.
- The sparse `outer_join` and `canonicalize_entries`, and `squared_distance` of two sparse vectors, panic with a message that starts with "parallel slice length mismatch" if a storage gives different numbers of indices and values. Earlier versions ignored a value or panicked with an index error. The sparse `dot` panics in the same case, also if one of the two vectors has no indices. Earlier versions returned zero if one vector had no indices.
- `DenseVector::indices` panics if the index type cannot represent the length of the vector. In earlier versions, it returned a wrapped range.

### Performance

- The `FromCanonicalPairs` constructor of `SparseVecStorage` reserves the upper bound of the size hint. If most of the reserved memory holds no entry, the constructor releases it. The sparse operators `+`, `-`, `*`, and `mul_add` use this constructor, so they reserve the memory of the result one time, and the buffers do not grow in steps. They release the memory of the entries that they drop.
- The dense `dot` and `squared_distance` are about 6 times faster for `f32` vectors with 1,000 or more components. The mixed `squared_distance` of a dense and a sparse vector is about 10 times faster for a dense vector with 1,000,000 components and a sparse vector with 10,000 entries.
- `from_iter_lossy` of `SparseVecStorage` takes a linear scan instead of a sort if no index of the input is smaller than the index before it. This input needs no buffer other than the buffers of the indices and of the values. Other input needs a temporary buffer that holds all pairs, so its peak memory use is higher than in earlier versions.
- `from_iter_lossy` of `SparseArrayVecStorage` uses `size_of::<usize>() * N` more bytes of stack than in earlier versions if an index of the input is smaller than the index before it. The function keeps the order of equal indices in a scratch array of `N` positions. Other input uses no scratch array.
- With the feature `serde`, the deserialization of `DenseVecStorage` and `SparseVecStorage` releases unused buffer capacity. The sparse deserialization checks the order and removes zero values in place, so it does not build a second pair of buffers.

### Security

- n/a

### Other

- Replace the glob re-exports of the submodules in `lib.rs`, `dense.rs`, and `sparse.rs` with explicit lists. The public paths do not change.
- Correct the docs of `GenericSparseVec`, `SparseStorage`, `FromCanonicalPairs`, `Vector`, and the error types of the sparse storages. The `index` field of the errors holds an index value, not a position.
- The panic message of two dense vectors with different numbers of components is the same for every operation. It starts with "dimension mismatch", as before, and it now says how to correct the call.
- Remove the unused `cargo-expand` step from CI, and make `CONTRIBUTING.md` list the checks that CI runs.

## [0.5.0] - 2026-12-18

### Added

- `DenseSlice`, a dense vector that borrows a `&[T]` and gives read access only, with its storage `DenseSliceStorage`. The vector is `Copy` and does not need `std` or `alloc`. `DenseSlice::from_slice` is a `const fn`, so a `static` item can contain the vector.
- `as_slice` on each dense vector, which gives a `DenseSlice` of the same components without a copy.
- `DenseSlice::to_vec`, which copies the components into a `DenseVec`. It requires the feature `alloc`.
- `DenseVec::resize`, which changes the number of components and gives each new component a given value, as `Vec::resize` does. It requires the feature `alloc`.
- `SparseSlice`, a sparse vector that borrows a `&[Idx]` and a `&[T]` and gives read access only, with its storage `SparseSliceStorage`. The vector is `Copy` and does not need `std` or `alloc`. It can contain stored zeros. `SparseSlice::from_canonical_slices` is a `const fn`, so a `static` item can contain the vector. This function trusts the caller to give strictly increasing indices.
- `SparseSlice::try_from_slices`, which creates a `SparseSlice` after a check of the lengths and of the order of the indices. It returns the new error type `SparseSliceStorageError`, which implements `Display` and `core::error::Error`.
- `as_slice` on each sparse vector, which gives a `SparseSlice` of the same entries without a copy or a check of the order.
- `SparseSlice::to_vec`, which copies the entries that are not zero into a `SparseVec`. It requires the feature `alloc`.
- `dot`, `squared_distance`, and `distance` accept two dense vectors, or two sparse vectors, with different storages, such as `Vec`, `ArrayVec`, and a slice.
- `squared_distance` and `distance` accept a sparse vector and then a dense vector, with each storage.
- The trait `ToUsize`, which converts an index to `usize`, or gives `None` if `usize` cannot represent the value. The crate implements it for `u8`, `u16`, `u32`, `u64`, and `usize`.
- The trait `AddScaledAssign`, in the crate root and in `prelude`. Its method `add_scaled_assign(factor, &rhs)` computes `self = self + factor * rhs` in place. A dense vector with mutable storage accepts a dense or sparse right side with each storage. For a dense right side, the method panics if the lengths are different. For a sparse right side, it changes only the components at stored indices, and its time depends on the number of stored values only. It panics if an index is at or beyond the dense length, and `self` then does not change if the right side is canonical. It also panics if a custom sparse storage gives different numbers of indices and values. The method does not allocate memory and does not need the feature `alloc`. This trait is new: it does not restore the traits `AddScaled` and `AddAssignScaled` that version 0.3.0 removed. It is not the same operation as `mul_add_assign`, which computes `self = self * a + b`.
- The optional feature `serde`, which makes each dense vector implement `serde::Serialize`, and `DenseVec` and `DenseArrayVec` implement `serde::Deserialize`. The feature is not on by default and it does not need `std`. A dense vector serializes as a sequence of its values, and the form does not depend on the storage: a `DenseSlice` gives the same serialized form as a `DenseVec` with the same values, and a serialized `DenseVec` can be read as a `DenseArrayVec` with sufficient capacity. A change to this form is a breaking change.
- Each sparse vector implements `serde::Serialize` under the feature `serde`, and `SparseVec` and `SparseArrayVec` implement `serde::Deserialize`. A sparse vector serializes as a structure with the fields `indices` and `values`, which are sequences of equal length. The form does not depend on the storage, so a `SparseSlice` gives the same serialized form as a `SparseVec` with the same stored entries, and a serialized `SparseSlice` can be read as a `SparseVec`. The deserializer returns an error if the two sequences have different lengths, or if the indices are not strictly increasing. It removes the entries with a zero value. For a `SparseArrayVec`, all entries of the input count toward the capacity, including the entries with a zero value. A change to this form is a breaking change.

### Changed

- Breaking: `values_mut` and `indices_mut` moved from `DenseStorage` and `SparseStorage` to the new traits `DenseStorageMut` and `SparseStorageMut`. The arithmetic operators of a dense vector require `DenseStorageMut`, and so does `AddScaledAssign`, in place or not: `+`, `-`, `*`, `/`, `mul_add`, their assign forms, and `add_scaled_assign`. To correct your code, add the mutable trait to the bounds, or import it.
- Breaking: a custom storage type that gives mutable access must implement two traits. To correct your code, move `values_mut` and `indices_mut` to an implementation of `DenseStorageMut` or `SparseStorageMut`.
- Breaking: `try_from_iter` of a sparse vector now checks the order of all entries, including entries with a zero value. An entry with a zero value that is out of order, or that has the same index as the entry before or after it, is an error. To correct your code, remove the entries with a zero value from the input before the call, or give all entries in strictly increasing order of the indices.
- Breaking: if the first entry that does not fit in a `SparseArrayVec` is also out of order or a duplicate, `try_from_iter` now returns `UnsortedIndices` or `DuplicateIndices` instead of `StorageExceeded`. To correct your code, handle these two errors for such input.
- Breaking: the compiler no longer infers the storage of the right operand of `dot`, `squared_distance`, and `distance` from the left operand. If the compiler reports that type annotations are necessary, give the type of the right operand, such as `DenseVec<f64>`.
- Breaking: `squared_distance` and `distance` of a sparse vector no longer convert a right operand such as `&&SparseVec`, `&Box<SparseVec>`, or `&Rc<SparseVec>` to `&SparseVec`. The compiler reports that a trait bound is not satisfied. To correct your code, give one direct reference to the vector. If `candidate` is a `&SparseVec`, give `candidate` instead of `&candidate`. If `candidate` is a `&&SparseVec`, give `*candidate`. If `boxed` is a `Box<SparseVec>`, give `&*boxed` instead of `&boxed`.
- Breaking: `Index` requires the new trait `ToUsize`. To correct your code, implement `ToUsize` for each custom index type.
- Breaking: `squared_distance` and `distance` of a dense vector and a sparse vector require `Idx: Index` instead of `Idx: Into<usize>`. To correct generic code, add the bound `Idx: Index`. To correct your code for a custom index type, implement `Index` for it.
- Breaking: `inner_join` requires that the merge function implements `Fn(Idx, &T, &T) -> T`. Before, only the iteration of the returned `InnerJoin` required this bound. To correct generic code, add this bound to the type of the merge function.
- Updated dependencies:
  - `criterion` from `0.5` to `0.7`

### Deprecated

- n/a

### Removed

- n/a

### Fixed

- The examples in `README.md` called constructors that do not exist. Its table of features omitted `alloc`, and its section about index types said that any `Ord + Copy` type works, but an index type must implement `Index`.
- `dot` of a dense vector and a sparse vector panicked in a debug build if the dense vector had more components than the maximum value of the index type, for example 256 components with a `u8` index.
- `dot` of a dense vector and a sparse vector and `squared_distance` of a dense vector and a sparse vector now both panic if a custom sparse storage gives different numbers of indices and values. Before, `dot` stopped at the shorter slice and gave a result without an error.
- `squared_distance` and `distance` of a dense vector and a sparse vector did not compile with `u32` or `u64` indices.
- `inner_join` gave the right value first and the left value second to the merge function if the right input had fewer entries than the left input. The merge function now always gets the left value first.

### Performance

- The time of `dot` of a dense vector and a sparse vector now depends on the number of stored entries only, not on the number of dense components.

### Security

- n/a

### Other

- The storage error types now derive `thiserror::Error` instead of implementing `Display` and `core::error::Error` by hand. The `Error` trait is therefore implemented for all of them, `SparseVecStorageError`, `SparseArrayVecStorageError`, and `DenseVecStorageError` included, and their messages are unchanged.

## [0.4.0] - 2026-06-22

### Added

- `InnerJoin` struct and `inner_join` function for galloping-based inner join of two sorted sparse-vector entry slices.
- `dot_gallop` function exposed as public API for direct use of the galloping dot product algorithm.
- `TryFromIterator` and `FromIteratorLossy` traits in crate root for fallible and truncating collection construction.
- `FromCanonicalPairs` trait for constructing storage from already-canonical pairs.
- `sparse::util` module with `canonicalize_entries` helper to sort, deduplicate, and drop zero entries from mutable index/value slices.
- `DenseStorage` and `SparseStorage` traits as the storage abstraction of the generic vector types.
- `libm` feature for `no_std` support of `Distance::distance` (via `num-traits/libm`).

### Changed

- `GenericSparseVec<Idx, T, S>` takes `Idx` as its first type parameter.
- Cross-type operations (`Dot`, `Distance`) with `DenseVector` require `Idx: Into<usize>`.
- `SparseVecStorage` and `SparseArrayVecStorage` storage layout changed from AoS to SoA.
- Construction now uses `TryFromIterator`, `FromIteratorLossy`, and `FromCanonicalPairs`.
- `Dot<SparseVector<T>>` and `Distance<SparseVector<T>>` now implemented for `DenseVector<T>`.
- The binary operators of dense vectors (`Add`, `Sub`, `MulAdd`) and the sparse `MulAdd` take `&Self` for the right-hand side.
- Replace naïve linear probing dot product algorithm with a galloping one.
- Updated dependencies:
  - `arrayvec` from `0.4` to `0.7`
- Bumped MSRV to `1.85.1`
- Bumped edition from `2015` to `2024`

### Deprecated

- n/a

### Removed

- `ordered_iter` dependency.
- `.travis.yml`.
- `VectorOps`, `VectorAssignOps`, `VectorRef`, `VectorAssign`, `VectorAssignRef` traits.

### Fixed

- Sparse `squared_distance` now uses outer join: previously used inner join, silently producing wrong results for non-matching indices.
- Sparse `From` validates invariants: previously accepted unsorted, duplicate, or zero-valued entries without error.

### Performance

- n/a

### Security

- n/a

### Other

- n/a

## [0.3.0] - 2018-05-12

### Added

- Stack-allocated variants `dense::stack::DenseVector<A>` and `sparse::stack::SparseVector<A>` backed by `ArrayVec`.
- `Distance` trait with `squared_distance` and `distance` methods.
- `Vector` trait as base trait for all vector types with associated `Scalar` type.
- `VectorOps`, `VectorAssignOps`, `VectorRef`, `VectorAssign`, `VectorAssignRef` traits.
- `Prelude` module re-exporting key traits.
- `no_std` support behind `std` feature flag (enabled by default).
- `nightly` feature flag for optional `missing_mpl` lint plugin.
- `missing_docs` lint.
- Support for `MulAdd`/`MulAddAssign` operations (replacing `AddScaled`/`AddAssignScaled`).

### Changed

- Complete module restructuring into `dense::heap`, `dense::stack`, `sparse::heap`, `sparse::stack` hierarchy.
- `Dot` trait now returns associated `Scalar` type instead of hard-coded `f64`.
- `DenseVector` and `SparseVector` no longer wrap components in `Item<T>`: they store `Vec<T>` and `Vec<(usize, T)>` directly.
- `IntoIterator` for `DenseVector` now yields `(usize, T)` instead of just `T`.
- Iteration now uses `ordered_iter` for sparse vector inner/outer joins.
- Operators now support both owned (`Self`) and reference (`&Self`) right-hand sides.
- Updated dependencies:
  - `ordered_iter` from `0.1` to `0.1`
  - `expectest` from `0.6` to `0.9`
- Added dependencies:
  - `arrayvec` at `0.4`
  - `num-traits` at `0.2`

### Removed

- `Item<T>` wrapper type.
- `AddScaled` and `AddAssignScaled` traits (replaced by `MulAdd`/`MulAddAssign` from `num-traits`).
- `dense_vec!` and `sparse_vec!` macros (migrate to `From`/`FromIterator`).

## [0.1.0] - 2017-02-18

Initial release.

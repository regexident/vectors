// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Vector representations for use in high dimensional vector spaces.
//!
//! ## Feature flags
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | `std`   | yes     | Enables the standard library. Without this the crate is `no_std`. |
//! | `alloc` | yes (via `std`) | Enables `Vec`-backed types (`DenseVec`, `SparseVec`). Disable for pure `no_std`. |
//! | `libm`  | no      | Uses `libm` to provide `Real::sqrt` under `no_std` (for `Distance::distance`). |
//! | `serde` | no      | Enables serialization of vectors through the crate `serde`. See the section "Serialized form" of [`dense`] for a dense vector, and of [`sparse`] for a sparse vector. |

#![cfg_attr(not(feature = "std"), no_std)]
#![warn(missing_docs)]

#[cfg(not(feature = "std"))]
extern crate core as std;

#[cfg(feature = "alloc")]
extern crate alloc;

use std::ops::AddAssign;

#[cfg(any(feature = "std", feature = "libm"))]
use num_traits::real::Real;
use num_traits::{Num, One, Zero};

pub mod dense;
pub mod sparse;

mod common;
mod iter;

pub use self::iter::*;

// Compiles the examples in "README.md" as doctests. The examples need the
// `Vec`-backed types and `Distance::distance`, so the doctests exist only in
// the feature sets that provide both.
#[cfg(all(doctest, feature = "alloc", any(feature = "std", feature = "libm")))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// The crate's prelude
pub mod prelude {
    pub use super::{AddScaledAssign, Distance, Dot, Vector};
}

/// Numeric index types that can be used to identify vector components.
///
/// This trait is implemented for standard unsigned integer types:
/// `u8`, `u16`, `u32`, `u64`, and `usize`. Any type implementing
/// `Index` must satisfy the constraints required for position
/// arithmetic and comparison (addition, ordering, zero, and one),
/// and convert from and to `usize`.
pub trait Index: Zero + One + Ord + AddAssign + Copy + FromUsize + ToUsize {}

impl Index for u8 {}
impl Index for u16 {}
impl Index for u32 {}
impl Index for u64 {}
impl Index for usize {}

/// Conversion from `usize` to an index type.
///
/// Implemented for `u8`, `u16`, `u32`, `u64`, and `usize`.
pub trait FromUsize: Sized {
    /// Convert from `usize` to `Self`.
    ///
    /// If `Self` cannot represent `value`, the result is not specified, and it
    /// can be a wrapped value. For the integer types of this crate, the
    /// function wraps the value as an `as` cast does. Use
    /// [`try_from_usize`](FromUsize::try_from_usize) to check the value.
    fn from_usize(value: usize) -> Self;

    /// Convert from `usize` to `Self`, or return `None` if `Self` cannot
    /// represent `value`.
    ///
    /// # Examples
    ///
    /// ```
    /// use vectors::FromUsize;
    ///
    /// assert_eq!(u8::try_from_usize(255), Some(255));
    /// assert_eq!(u8::try_from_usize(256), None);
    /// ```
    fn try_from_usize(value: usize) -> Option<Self>;
}

impl FromUsize for u8 {
    fn from_usize(value: usize) -> Self {
        value as u8
    }

    fn try_from_usize(value: usize) -> Option<Self> {
        u8::try_from(value).ok()
    }
}
impl FromUsize for u16 {
    fn from_usize(value: usize) -> Self {
        value as u16
    }

    fn try_from_usize(value: usize) -> Option<Self> {
        u16::try_from(value).ok()
    }
}
impl FromUsize for u32 {
    fn from_usize(value: usize) -> Self {
        value as u32
    }

    fn try_from_usize(value: usize) -> Option<Self> {
        u32::try_from(value).ok()
    }
}
impl FromUsize for u64 {
    fn from_usize(value: usize) -> Self {
        value as u64
    }

    fn try_from_usize(value: usize) -> Option<Self> {
        u64::try_from(value).ok()
    }
}
impl FromUsize for usize {
    fn from_usize(value: usize) -> Self {
        value
    }

    fn try_from_usize(value: usize) -> Option<Self> {
        Some(value)
    }
}

/// Conversion from an index type to `usize`.
///
/// Implemented for `u8`, `u16`, `u32`, `u64`, and `usize`.
pub trait ToUsize: Sized {
    /// Converts `self` to `usize`.
    ///
    /// Returns `None` if `usize` cannot represent the value, for example a
    /// large `u64` value on a 32-bit target. An operation with a dense vector
    /// handles such an index as beyond the length of the vector.
    fn to_usize(self) -> Option<usize>;
}

impl ToUsize for u8 {
    fn to_usize(self) -> Option<usize> {
        Some(usize::from(self))
    }
}
impl ToUsize for u16 {
    fn to_usize(self) -> Option<usize> {
        Some(usize::from(self))
    }
}
impl ToUsize for u32 {
    fn to_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}
impl ToUsize for u64 {
    fn to_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}
impl ToUsize for usize {
    fn to_usize(self) -> Option<usize> {
        Some(self)
    }
}

/// Scalar value types that can be stored as vector components.
///
/// This trait is implemented for `f32` and `f64`. Implementors must
/// be [`Num`] (supporting basic arithmetic) and
/// [`Copy`].
pub trait Value: Num + Copy {}

impl Value for f32 {}
impl Value for f64 {}

/// The base trait for vector types. It gives the number of stored components.
pub trait Vector {
    /// The type of the `Vector`'s scalar components.
    type Value;

    /// The number of stored components of `self`.
    ///
    /// For a dense vector, this is its length. For a sparse vector, this is the
    /// number of stored entries, not the dimension.
    #[must_use]
    fn len(&self) -> usize;

    /// `true` if `self.len() == 0`, otherwise `false`.
    #[must_use]
    fn is_empty(&self) -> bool;
}

/// The trait for types supporting the calculation of the dot product
pub trait Dot<Rhs = Self>: Sized {
    /// The scalar type returned by `self`'s dot product
    type Output;

    /// Calculates the dot-product between `self` and `rhs`.
    #[must_use]
    fn dot(&self, rhs: &Rhs) -> Self::Output;
}

/// The trait for types supporting the calculation of distance
pub trait Distance<Rhs = Self>: Sized {
    /// The scalar type returned by `self`'s distance
    type Output;

    /// Calculates the squared euclidian distance between `self` and `rhs`.
    #[must_use]
    fn squared_distance(&self, rhs: &Rhs) -> Self::Output;

    /// Calculates the euclidian distance between `self` and `rhs`.
    #[cfg(any(feature = "std", feature = "libm"))]
    #[must_use]
    fn distance(&self, rhs: &Rhs) -> Self::Output
    where
        Self::Output: Real,
    {
        self.squared_distance(rhs).sqrt()
    }
}

/// The trait for types that can add a scaled vector to themselves in place.
///
/// [`add_scaled_assign`](AddScaledAssign::add_scaled_assign) computes
/// `self = self + factor * rhs`. For example, a training algorithm uses this
/// operation to change a weight vector.
///
/// This operation is different from `mul_add_assign` of the trait
/// [`MulAddAssign`](num_traits::MulAddAssign). The call
/// `self.mul_add_assign(a, &b)` computes `self = self * a + b`, so it scales
/// `self`. The call `self.add_scaled_assign(factor, &rhs)` scales `rhs` only.
///
/// # Examples
///
/// ```
/// use num_traits::MulAddAssign;
/// use vectors::dense::{DenseArrayVec, DenseVector};
/// use vectors::{AddScaledAssign, TryFromIterator};
///
/// let rhs: DenseArrayVec<i32, 2> = DenseArrayVec::try_from_iter([10, 20]).unwrap();
///
/// let mut sum: DenseArrayVec<i32, 2> = DenseArrayVec::try_from_iter([1, 2]).unwrap();
/// sum.add_scaled_assign(3, &rhs);
/// assert_eq!(sum.values(), [31, 62]);
///
/// let mut product: DenseArrayVec<i32, 2> = DenseArrayVec::try_from_iter([1, 2]).unwrap();
/// product.mul_add_assign(3, &rhs);
/// assert_eq!(product.values(), [13, 26]);
/// ```
pub trait AddScaledAssign<T, Rhs = Self>: Sized {
    /// Computes `self = self + factor * rhs` in place.
    ///
    /// Each implementation documents the right operands that cause a panic.
    fn add_scaled_assign(&mut self, factor: T, rhs: &Rhs);
}

//! Input generators that more than one benchmark file uses.
//!
//! Each benchmark file is a separate crate, so a file that does not use every
//! item gets a warning for the unused ones.
#![allow(dead_code)]

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashSet;

use vectors::TryFromIterator;
use vectors::sparse::SparseVec;

pub type SparsePair = (Vec<(usize, f64)>, Vec<(usize, f64)>);

pub fn rng() -> StdRng {
    StdRng::seed_from_u64(42)
}

pub fn generate_sorted_indices(
    rng: &mut StdRng,
    nnz: usize,
    range_start: usize,
    range_end: usize,
) -> Vec<usize> {
    let mut set: HashSet<usize> = HashSet::with_capacity(nnz);
    while set.len() < nnz {
        let idx = rng.gen_range(range_start..range_end);
        set.insert(idx);
    }
    let mut result: Vec<usize> = set.into_iter().collect();
    result.sort_unstable();
    result
}

pub fn zip_with_values(rng: &mut StdRng, indices: Vec<usize>) -> Vec<(usize, f64)> {
    indices
        .into_iter()
        .map(|i| (i, rng.gen_range(0.1..1.0)))
        .collect()
}

pub fn make_sparse(data: &[(usize, f64)]) -> SparseVec<usize, f64> {
    SparseVec::try_from_iter(data.iter().copied()).unwrap()
}

pub fn generate_balanced_high_overlap(nnz: usize) -> SparsePair {
    let mut rng = rng();
    let overlap = (nnz as f64 * 0.80) as usize;
    let non_overlap = nnz - overlap;
    let range_size = nnz * 2;

    let a_indices = generate_sorted_indices(&mut rng, nnz, 0, range_size);
    let mut b_indices = a_indices[..overlap].to_vec();
    let b_extra = generate_sorted_indices(
        &mut rng,
        non_overlap,
        range_size,
        range_size + non_overlap * 2,
    );
    b_indices.extend(b_extra);
    b_indices.sort_unstable();

    let a = zip_with_values(&mut rng, a_indices);
    let b = zip_with_values(&mut rng, b_indices);
    (a, b)
}

pub fn generate_balanced_low_overlap(nnz: usize) -> SparsePair {
    let mut rng = rng();
    let overlap = ((nnz as f64) * 0.01).max(1.0) as usize;
    let non_overlap = nnz - overlap;
    let range_size = nnz * 100;

    let a_indices = generate_sorted_indices(&mut rng, nnz, 0, range_size);
    let mut b_indices = a_indices[..overlap].to_vec();
    let b_extra = generate_sorted_indices(
        &mut rng,
        non_overlap,
        range_size,
        range_size + non_overlap * 2,
    );
    b_indices.extend(b_extra);
    b_indices.sort_unstable();

    let a = zip_with_values(&mut rng, a_indices);
    let b = zip_with_values(&mut rng, b_indices);
    (a, b)
}

pub fn generate_skewed_low_overlap(nnz_small: usize, nnz_large: usize) -> SparsePair {
    let mut rng = rng();
    let overlap = ((nnz_small as f64) * 0.01).max(1.0) as usize;
    let non_overlap_small = nnz_small - overlap;
    let non_overlap_large = nnz_large - overlap;
    let range_small = nnz_small * 100;

    let a_indices = generate_sorted_indices(&mut rng, nnz_small, 0, range_small);
    let overlap_indices = a_indices[..overlap].to_vec();
    let a_rest = generate_sorted_indices(
        &mut rng,
        non_overlap_small,
        range_small,
        range_small + non_overlap_small * 100,
    );

    let mut a_all = overlap_indices.clone();
    a_all.extend(a_rest);
    a_all.sort_unstable();

    let mut b_indices = overlap_indices;
    let b_extra = generate_sorted_indices(
        &mut rng,
        non_overlap_large,
        range_small + non_overlap_small * 100,
        range_small + non_overlap_small * 100 + non_overlap_large * 10,
    );
    b_indices.extend(b_extra);
    b_indices.sort_unstable();

    let a = zip_with_values(&mut rng, a_all);
    let b = zip_with_values(&mut rng, b_indices);
    (a, b)
}

pub fn generate_skewed_no_overlap(nnz_small: usize, nnz_large: usize) -> SparsePair {
    let mut rng = rng();
    let range_small = nnz_small * 100;

    let a_indices = generate_sorted_indices(&mut rng, nnz_small, 0, range_small);
    let b_indices = generate_sorted_indices(
        &mut rng,
        nnz_large,
        range_small,
        range_small + nnz_large * 10,
    );

    let a = zip_with_values(&mut rng, a_indices);
    let b = zip_with_values(&mut rng, b_indices);
    (a, b)
}

pub fn generate_extreme_skew(nnz_small: usize, nnz_large: usize) -> SparsePair {
    let mut rng = rng();
    let range_small = nnz_small * 100;

    let a_indices = generate_sorted_indices(&mut rng, nnz_small, 0, range_small);
    let b_indices = generate_sorted_indices(&mut rng, nnz_large, 0, nnz_large * 10);

    let a = zip_with_values(&mut rng, a_indices);
    let b = zip_with_values(&mut rng, b_indices);
    (a, b)
}

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

use vectors::AddScaledAssign;
use vectors::Distance;
use vectors::Dot;
use vectors::TryFromIterator;
use vectors::dense::DenseVec;
use vectors::sparse::SparseVec;

mod common;

use common::{
    generate_balanced_high_overlap, generate_balanced_low_overlap, generate_skewed_low_overlap,
    make_sparse,
};

fn max_index(data: &[(usize, f64)]) -> usize {
    data.iter().map(|(i, _)| *i).max().unwrap_or(0)
}

fn make_dense_from_sparse(data: &[(usize, f64)], dim: usize) -> DenseVec<f64> {
    let mut values = vec![0.0; dim];
    for &(i, v) in data.iter() {
        values[i] = v;
    }
    DenseVec::try_from_iter(values).unwrap()
}

fn add_mixed_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    a: &[(usize, f64)],
    b: &[(usize, f64)],
) {
    let dim = max_index(a).max(max_index(b)) + 1;
    let dense = make_dense_from_sparse(a, dim);
    let sparse = make_sparse(b);

    group.bench_function("dense_dot_sparse", |bencher| {
        bencher.iter(|| black_box(dense.dot(black_box(&sparse))))
    });

    group.bench_function("sparse_dot_dense", |bencher| {
        bencher.iter(|| black_box(sparse.dot(black_box(&dense))))
    });

    group.bench_function("squared_distance", |bencher| {
        bencher.iter(|| black_box(dense.squared_distance(black_box(&sparse))))
    });

    group.bench_function("distance", |bencher| {
        bencher.iter(|| black_box(dense.distance(black_box(&sparse))))
    });
}

fn bench_mixed(c: &mut Criterion) {
    let (a, b) = generate_balanced_high_overlap(1000);
    add_mixed_benches(
        &mut c.benchmark_group("mixed/balanced_high_overlap"),
        &a,
        &b,
    );

    let (a, b) = generate_balanced_low_overlap(1000);
    add_mixed_benches(&mut c.benchmark_group("mixed/balanced_low_overlap"), &a, &b);

    let (a, b) = generate_skewed_low_overlap(100, 1000);
    add_mixed_benches(&mut c.benchmark_group("mixed/skewed_low_overlap"), &a, &b);
}

/// A dense vector with `length` components, and a sparse vector with 10 stored
/// values. The indices are spread over the full length of the dense vector.
fn dense_and_ten_entries(length: u32) -> (DenseVec<f64>, SparseVec<u32, f64>) {
    let dense = DenseVec::try_from_iter((0..length).map(|_| 0.5)).unwrap();
    let sparse =
        SparseVec::try_from_iter((0..10).map(|entry| (entry * (length / 10), 0.5))).unwrap();

    (dense, sparse)
}

/// `dot` with 10 stored values. The time must not increase with the number of
/// dense components, apart from the effect of the memory caches.
fn bench_dot_by_dense_length(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("mixed/dot_by_dense_length");

    for length in [1_000_u32, 100_000, 1_000_000] {
        let (dense, sparse) = dense_and_ten_entries(length);

        group.bench_function(BenchmarkId::from_parameter(length), |bencher| {
            bencher.iter(|| black_box(black_box(&dense).dot(black_box(&sparse))))
        });
    }
}

/// `add_scaled_assign` with 10 stored values. The time must not increase with
/// the number of dense components, apart from the effect of the memory caches.
fn bench_add_scaled_by_dense_length(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("mixed/add_scaled_by_dense_length");

    for length in [1_000_u32, 100_000, 1_000_000] {
        // All iterations change the same dense vector. A copy for each iteration
        // would add a time that depends on the length.
        let (mut dense, sparse) = dense_and_ten_entries(length);

        group.bench_function(BenchmarkId::from_parameter(length), |bencher| {
            bencher.iter(|| {
                black_box(&mut dense).add_scaled_assign(black_box(1e-9), black_box(&sparse))
            })
        });
    }
}

criterion_group!(
    benches,
    bench_mixed,
    bench_dot_by_dense_length,
    bench_add_scaled_by_dense_length
);
criterion_main!(benches);

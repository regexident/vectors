use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

use num_traits::MulAdd;
use vectors::Distance;
use vectors::Dot;
use vectors::sparse::{Join, dot_gallop, inner_join, outer_join};

mod common;

use common::{
    generate_balanced_high_overlap, generate_balanced_low_overlap, generate_extreme_skew,
    generate_skewed_low_overlap, generate_skewed_no_overlap, make_sparse,
};

fn add_sparse_benches(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    a: &[(usize, f64)],
    b: &[(usize, f64)],
) {
    // Split AoS pairs into SoA slices for join/dot benchmarks
    let a_i: Vec<usize> = a.iter().map(|(i, _)| *i).collect();
    let a_v: Vec<f64> = a.iter().map(|(_, v)| *v).collect();
    let b_i: Vec<usize> = b.iter().map(|(i, _)| *i).collect();
    let b_v: Vec<f64> = b.iter().map(|(_, v)| *v).collect();

    // Join benchmarks

    group.bench_function("inner_join", |bencher| {
        bencher.iter(|| {
            let result: Vec<(usize, f64)> = inner_join(
                black_box(&a_i),
                black_box(&a_v),
                black_box(&b_i),
                black_box(&b_v),
                |_key: usize, l: &f64, r: &f64| *l + *r,
            )
            .collect();
            black_box(result);
        })
    });

    group.bench_function("outer_join", |bencher| {
        bencher.iter(|| {
            let result: Vec<(usize, f64)> = outer_join(
                black_box(&a_i),
                black_box(&a_v),
                black_box(&b_i),
                black_box(&b_v),
                |_key: usize, join| match join {
                    Join::Left(v) => *v,
                    Join::Right(v) => *v,
                    Join::Both(a, b) => *a + *b,
                },
            )
            .collect();
            black_box(result);
        })
    });

    // Dot benchmarks on slices

    group.bench_function("dot_gallop", |bencher| {
        bencher.iter(|| {
            let (s_i, s_v, l_i, l_v) = if a_i.len() <= b_i.len() {
                (
                    black_box(&a_i),
                    black_box(&a_v),
                    black_box(&b_i),
                    black_box(&b_v),
                )
            } else {
                (
                    black_box(&b_i),
                    black_box(&b_v),
                    black_box(&a_i),
                    black_box(&a_v),
                )
            };
            black_box(dot_gallop(s_i, s_v, l_i, l_v))
        })
    });

    let sv_a = make_sparse(a);
    let sv_b = make_sparse(b);

    group.bench_function("dot", |bencher| {
        bencher.iter(|| black_box(sv_a.dot(black_box(&sv_b))))
    });

    group.bench_function("squared_distance", |bencher| {
        bencher.iter(|| black_box(sv_a.squared_distance(black_box(&sv_b))))
    });

    group.bench_function("distance", |bencher| {
        bencher.iter(|| black_box(sv_a.distance(black_box(&sv_b))))
    });

    group.bench_function("add", |bencher| {
        bencher.iter(|| black_box(sv_a.clone() + black_box(&sv_b)))
    });

    group.bench_function("sub", |bencher| {
        bencher.iter(|| black_box(sv_a.clone() - black_box(&sv_b)))
    });

    group.bench_function("mul", |bencher| {
        bencher.iter(|| black_box(sv_a.clone() * 2.0))
    });

    group.bench_function("mul_assign", |bencher| {
        bencher.iter(|| {
            let mut scaled = sv_a.clone();
            scaled *= 2.0;
            black_box(scaled)
        })
    });

    group.bench_function("mul_add", |bencher| {
        bencher.iter(|| black_box(sv_a.clone().mul_add(2.0, &sv_b)))
    });
}

fn bench_sparse(c: &mut Criterion) {
    let (a, b) = generate_balanced_high_overlap(1000);
    add_sparse_benches(
        &mut c.benchmark_group("sparse/balanced_high_overlap"),
        &a,
        &b,
    );

    let (a, b) = generate_balanced_low_overlap(1000);
    add_sparse_benches(
        &mut c.benchmark_group("sparse/balanced_low_overlap"),
        &a,
        &b,
    );

    let (a, b) = generate_skewed_low_overlap(100, 100_000);
    add_sparse_benches(&mut c.benchmark_group("sparse/skewed_low_overlap"), &a, &b);

    let (a, b) = generate_skewed_no_overlap(100, 100_000);
    add_sparse_benches(&mut c.benchmark_group("sparse/skewed_no_overlap"), &a, &b);

    let (a, b) = generate_extreme_skew(10, 1_000_000);
    add_sparse_benches(&mut c.benchmark_group("sparse/extreme_skew"), &a, &b);
}

criterion_group!(benches, bench_sparse);
criterion_main!(benches);

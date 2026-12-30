// benchmarks for engine::legacy::utilities, run with: cargo bench

use benchmarks::random_vec;
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use engine::legacy::utilities::{matmul, rms_norm, soft_max};
use std::hint::black_box;

// throughput is in weights per second
fn bench_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("matmul");
    // (rows, columns), the last two are big enough to use several cores
    for (d, n) in [(288, 288), (768, 288), (2048, 768), (32000, 288)] {
        let w = random_vec(d * n);
        let x = random_vec(n);
        let mut out = vec![0.0f32; d];
        group.throughput(Throughput::Elements((d * n) as u64));
        group.bench_function(BenchmarkId::from_parameter(format!("{d}x{n}")), |b| {
            b.iter(|| matmul(black_box(&mut out), black_box(&x), black_box(&w)))
        });
    }
    group.finish();
}

fn bench_rms_norm(c: &mut Criterion) {
    let mut group = c.benchmark_group("rms_norm");
    // typical values of dim
    for n in [288, 768, 4096] {
        let x = random_vec(n);
        let weight = random_vec(n);
        let mut out = vec![0.0f32; n];
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter(|| rms_norm(black_box(&mut out), black_box(&x), black_box(&weight)))
        });
    }
    group.finish();
}

fn bench_soft_max(c: &mut Criterion) {
    let mut group = c.benchmark_group("soft_max");
    // attention scores (up to seq_len) and logits (vocab_size)
    for n in [256, 2048, 32000] {
        let x = random_vec(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(BenchmarkId::from_parameter(n), |b| {
            // soft_max overwrites its input, so every run gets a fresh copy (not timed)
            b.iter_batched_ref(|| x.clone(), |x| soft_max(black_box(x)), BatchSize::SmallInput)
        });
    }
    group.finish();
}

criterion_group!(benches, bench_matmul, bench_rms_norm, bench_soft_max);
criterion_main!(benches);

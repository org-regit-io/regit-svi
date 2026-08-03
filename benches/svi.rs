// Copyright 2026 Regit.io — Nicolas Koenig
// SPDX-License-Identifier: Apache-2.0

//! Criterion performance benchmarks.
//!
//! Criterion provides warm-up, statistical sampling, HTML reports, and saved
//! baseline comparison. Correctness belongs to the test and oracle suites;
//! benchmark measurements do not participate in mathematical validation.

#![allow(clippy::expect_used)] // Infallible benchmark fixtures have checked constants.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use regit_svi::calibration::{least_squares, quasi_explicit};
use regit_svi::market::quote::Quote;
use regit_svi::no_arb::butterfly::{butterfly_scan, g};
use regit_svi::smile::conversion::{jw_to_raw, raw_to_jw};
use regit_svi::smile::raw::RawSvi;
use regit_svi::surface::ssvi::{Phi, Ssvi};

fn slice() -> RawSvi {
    RawSvi::new(0.04, 0.4, -0.3, 0.05, 0.15).expect("benchmark fixture is a valid Raw SVI slice")
}

fn synthetic_quotes() -> Vec<Quote> {
    let truth = slice();
    [-0.4, -0.25, -0.1, 0.0, 0.1, 0.25, 0.4]
        .iter()
        .map(|&k| {
            Quote::new(k, truth.total_variance(k), 1.0)
                .expect("benchmark quote has finite, non-negative inputs")
        })
        .collect()
}

fn bench_raw(c: &mut Criterion) {
    let mut group = c.benchmark_group("raw");
    let svi = slice();
    group.bench_function("total_variance", |b| {
        b.iter(|| svi.total_variance(black_box(0.12)));
    });
    group.bench_function("derivatives", |b| {
        b.iter(|| {
            (
                svi.w_prime(black_box(0.12)),
                svi.w_double_prime(black_box(0.12)),
            )
        });
    });
    group.finish();
}

fn bench_ssvi(c: &mut Criterion) {
    let mut group = c.benchmark_group("ssvi");
    let phi =
        Phi::modified_power_law(0.5, 0.5).expect("benchmark phi parameters satisfy their domain");
    let ssvi = Ssvi::new(-0.3, phi).expect("benchmark SSVI parameters satisfy their domain");
    group.bench_function("total_variance", |b| {
        b.iter(|| ssvi.total_variance(black_box(0.12), black_box(0.04)));
    });
    group.finish();
}

fn bench_arbitrage(c: &mut Criterion) {
    let mut group = c.benchmark_group("arbitrage");
    let svi = slice();
    group.bench_function("g", |b| {
        b.iter(|| g(black_box(&svi), black_box(0.12)));
    });
    group.bench_function("butterfly_scan", |b| {
        b.iter(|| butterfly_scan(black_box(&svi), -0.5, 0.5));
    });
    group.finish();
}

fn bench_conversion(c: &mut Criterion) {
    let mut group = c.benchmark_group("conversion");
    let raw = slice();
    let jump_wings = raw_to_jw(&raw, 1.0).expect("regular benchmark slice has a JW image");
    group.bench_function("raw_to_jw", |b| {
        b.iter(|| raw_to_jw(black_box(&raw), 1.0));
    });
    group.bench_function("jw_to_raw", |b| {
        b.iter(|| jw_to_raw(black_box(&jump_wings)));
    });
    group.finish();
}

fn bench_calibration(c: &mut Criterion) {
    let mut group = c.benchmark_group("calibration");
    let quotes = synthetic_quotes();
    let seed = slice();
    group.bench_function("quasi_explicit", |b| {
        b.iter(|| quasi_explicit::calibrate(black_box(&quotes)));
    });
    group.bench_function("levenberg_marquardt", |b| {
        b.iter(|| least_squares::refine(black_box(&quotes), black_box(&seed)));
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_raw,
    bench_ssvi,
    bench_arbitrage,
    bench_conversion,
    bench_calibration
);
criterion_main!(benches);

<!-- Copyright 2026 Regit.io — Nicolas Koenig -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Benchmarking regit-svi

Benchmarks are performance measurements, not correctness evidence. The
theorem, validation, error, and ArbitrageEvidence contracts in
[MATH.md](MATH.md) remain binding regardless of timing results.

## Scope

Criterion benchmarks live in benches/svi.rs and cover representative:

- Raw total-variance and derivative evaluation;
- SSVI total-variance evaluation;
- density-factor evaluation and the bounded Raw butterfly scan;
- Raw-to-Jump-Wings and Jump-Wings-to-Raw conversion;
- quasi-explicit slice calibration and LM slice refinement.

Inspect the current benchmark source for exact case names; this document does
not freeze a hand-maintained benchmark count.

## Run

Criterion 0.8 is development-only and requires Rust 1.86 or newer. Use the
repository toolchain or current stable, not the library-only Rust 1.85 check.

~~~sh
cargo bench --locked
~~~

To run a matching subset:

~~~sh
cargo bench --locked -- raw
cargo bench --locked -- calibration
~~~

Criterion writes local reports beneath target/criterion. Those reports are
build artifacts and are not committed.

Before comparing a change, run the correctness gate:

~~~sh
cargo test --all-targets --locked
cargo test --doc --locked
~~~

## Reproducible environment

Record at least:

~~~text
commit:
rustc -Vv:
cargo -V:
target triple:
profile and feature set:
CPU model / architecture:
logical and physical cores:
operating system / kernel:
power mode and thermal state:
background-load controls:
benchmark command and filter:
Criterion estimate and confidence interval:
~~~

Use the same machine, toolchain, target, feature set, power settings, and
benchmark filter for before/after measurements. Disable avoidable background
load. Warm the machine consistently and watch thermal throttling on long
calibration runs.

Virtualized and shared CI runners are useful smoke tests but weak evidence for
small regressions. Do not compare absolute values from different hosts as if
they were paired observations.

## Workload design

A benchmark should answer one named question. Keep model parameters, quote
sets, tolerances, constraint mode, initialization policy, and iteration limits
fixed.

When timing evaluation:

- validate/construct the model before the timed loop;
- consume results so the compiler cannot remove work;
- separate scalar value, derivatives, evidence, and allocation-heavy paths.

When timing diagnostics:

- state the requested and effective domain;
- preserve scan point counts and refinement policy;
- distinguish a clean path from a witnessed/refined violation path;
- do not alter tolerance to obtain a faster conclusion.

When timing calibration:

- record quote count, nonzero weights, strike span, noise, and conditioning;
- record starts, iteration/evaluation counts, termination, and final evidence;
- separate successful convergence, iteration limit, and constraint rejection;
- compare both wall time and work counts.

A faster calibration that stops earlier with a different termination or weaker
evidence is a different workload.

## Comparing results

Prefer Criterion's paired estimates and confidence intervals over a single
wall-clock observation. For a reported regression or improvement include:

- median/mean estimate and interval before and after;
- percentage and absolute change;
- whether intervals overlap;
- sample/warm-up configuration;
- correctness output and termination/evidence equivalence;
- an explanation tied to code or generated assembly when possible.

Small changes near timer noise are “no material conclusion,” not improvements.
Avoid universal nanosecond or throughput claims from one workstation.

## Adding a benchmark

Add a case when it protects an important hot path, a known regression, a new
algorithmic branch, or a user-visible scaling dimension. Reuse deterministic
fixtures where they represent the workload, but do not make benchmark setup
depend on network access or the Python oracle.

Review checklist:

- the case has a stable descriptive identifier;
- setup outside the measured loop is intentional;
- inputs pass public validation;
- the result is consumed;
- expensive clone/allocation behavior is either excluded or explicitly under
  study;
- correctness has a separate test;
- the case does not rely on undefined iteration order or ambient randomness;
- no generated report is committed.

## Performance contract

The project does not promise a fixed latency or allocation count through
semantic versioning. Public semantic guarantees include input validation,
mathematical formulas, typed errors, status/evidence meaning, and report
contents.

An optimization must not:

- turn a bounded scan into a stronger claim;
- drop root/search/termination evidence;
- replace a strict boundary with an approximate inclusive one;
- silently repair invalid input;
- change density measure or integration domain;
- skip independent post-calibration assessment.

If an optimization intentionally changes an algorithm or numerical result,
update MATH.md, CHANGELOG.md, relevant rustdoc/tests, and migration guidance in
the same pull request.

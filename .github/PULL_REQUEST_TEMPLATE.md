<!-- Copyright 2026 Regit.io — Nicolas Koenig -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

## Outcome

<!-- What user-visible problem does this solve? -->

## Mathematical and evidence contract

<!-- Primary source/equation; necessary/sufficient/N&S/numerical/bounded scope. -->

- [ ] No formula or evidence semantics changed.
- [ ] Formula/evidence changes are derived and traced in MATH.md.
- [ ] Strict boundaries, degeneracies, and binary64 uncertainty are covered.

## API and compatibility

<!-- Public API, typed errors, reports, MSRV, WASM, and migration impact. -->

- [ ] No public API or semantic compatibility change.
- [ ] MIGRATION.md and CHANGELOG.md describe the breaking/user-visible change.

## Verification

<!-- List exact commands and material results. -->

- [ ] cargo fmt --all --check
- [ ] cargo clippy --all-targets --all-features -- -D warnings
- [ ] cargo test --all-targets --locked
- [ ] cargo test --doc --locked
- [ ] strict cargo doc check
- [ ] Rust 1.85 library check
- [ ] wasm32-unknown-unknown library build
- [ ] cargo-deny and cargo-shear, when available
- [ ] oracle check/tests/lint, when numerical formulas changed
- [ ] package contents inspected

## Performance and dependencies

- [ ] No normal/build dependency was added.
- [ ] Development dependency changes are justified and audited.
- [ ] Benchmark impact is not material.
- [ ] BENCHMARKS.md methodology and before/after evidence are included.

## Risk and limitations

<!-- What remains inconclusive, bounded, heuristic, or deferred? -->

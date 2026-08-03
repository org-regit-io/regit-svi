# Copyright 2026 Regit.io — Nicolas Koenig
# SPDX-License-Identifier: Apache-2.0

# regit-svi — Task runner
# Run `just` to see available recipes.

# Quality gate — run all checks
check: fmt-check lint test doctest doc shear deny wasm package
    @echo "All checks passed."

# Format check
fmt-check:
    cargo fmt --all --check

# Format (fix)
fmt:
    cargo fmt --all

# Lint — zero warnings, all targets
lint:
    cargo clippy --all-targets --all-features -- -D warnings

# Run all tests
test:
    cargo test --all-targets --locked

# Run rustdoc examples separately so their count and failures stay visible
doctest:
    cargo test --doc --locked

# Build documentation
doc:
    RUSTDOCFLAGS="-D warnings -D missing-docs -D rustdoc::broken-intra-doc-links -D rustdoc::bare-urls" cargo doc --no-deps --locked

# Run the library quickstart example
example:
    cargo run --example quickstart

# Run benchmarks
bench:
    cargo bench

# Dependency / licence audit (requires cargo-deny)
deny:
    cargo deny check --hide-inclusion-graph

# Audit declared dependency usage (requires cargo-shear 1.13.3)
shear:
    cargo shear --deny-warnings --check-test-targets

# Verify the independently generated high-precision fixture
oracle:
    .oracle-venv/bin/python tools/oracle/check.py
    .oracle-venv/bin/python -m unittest discover -s tools/oracle -p 'test_*.py'
    .oracle-venv/bin/ruff check --config tools/oracle/pyproject.toml tools/oracle
    .oracle-venv/bin/ruff format --check --config tools/oracle/pyproject.toml tools/oracle

# Build and verify the exact publishable archive
package:
    cargo package --locked --allow-dirty

# WASM build smoke test — the crate is pure math and WASM-clean
wasm:
    cargo build --target wasm32-unknown-unknown --release

# Run property tests with extra cases
proptest:
    PROPTEST_CASES=5000 cargo test prop_

# Full CI pipeline
ci: fmt-check lint test doctest doc shear deny wasm package

# Run Miri for undefined-behaviour checks
miri:
    cargo +nightly miri test --lib

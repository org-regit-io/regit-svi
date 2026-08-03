<!-- Copyright 2026 Regit.io — Nicolas Koenig -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Independent numerical oracle

The oracle evaluates selected regit-svi formulas independently at 100 decimal
digits with mpmath. It exists to catch transcription, cancellation, overflow,
boundary, and fixture-drift defects that a Rust implementation comparing
against itself may miss.

It is external development tooling. It is not imported by the Rust library,
build scripts, tests, examples, or Criterion benchmark process, and it does not
change the zero normal/build dependency contract.

## Trust boundary

The oracle is an independent implementation, not a formal verifier:

- all mathematical inputs originate as decimal strings;
- calculations remain in mpmath values until deterministic decimal output;
- roots begin with explicit sign-changing brackets and use deterministic
  bisection;
- no binary64 Rust result is used to generate an expected value;
- the Martini–Mingone exterior maximum is explicitly a high-precision
  numerical cross-check, not a proof of global optimality;
- fixture generation is deterministic and checked byte for byte.

Higher precision reduces rounding error. It does not prove a continuum-wide
maximum or repair an incorrectly transcribed formula. The primary sources and
Rust-side evidence semantics remain those in [MATH.md](../../MATH.md).

## Contents

| File | Purpose |
| --- | --- |
| oracle.py | formula implementation and canonical fixture generator |
| test_oracle.py | generator determinism, bracket, small-x, and search tests |
| check.py | provenance/SPDX/pin audit plus no-write fixture check |
| requirements.lock | hash-pinned arithmetic dependency |
| requirements-dev.txt | exact-pinned lint/format tool |
| pyproject.toml | Ruff policy and Python target |
| THIRD_PARTY.md | package role, license, and artifact audit |
| ../../tests/fixtures/oracle_v1.txt | committed decimal fixture consumed by Rust tests |

Despite the historical filename oracle_v1.txt, its internal format identifier
is regit-svi-mpmath-oracle-v2 and the generator version is recorded in the
file. Consumers should dispatch on the internal format field, not the filename.

## Reproducible setup

Create an isolated environment at the repository root:

~~~sh
python3 -m venv .oracle-venv
.oracle-venv/bin/python -m pip install --require-hashes \
  -r tools/oracle/requirements.lock
.oracle-venv/bin/python -m pip install \
  -r tools/oracle/requirements-dev.txt
~~~

The correctness dependency is mpmath 1.4.1 from a universal wheel whose
SHA-256 is in requirements.lock. --only-binary=:all: prevents an unreviewed
source build fallback. Ruff 0.15.22 is platform-native development tooling and
never participates in fixture arithmetic.

Run the complete no-write gate:

~~~sh
.oracle-venv/bin/python tools/oracle/check.py
.oracle-venv/bin/python -m unittest discover -s tools/oracle -p 'test_*.py'
.oracle-venv/bin/ruff check --config tools/oracle/pyproject.toml tools/oracle
.oracle-venv/bin/ruff format --check --config tools/oracle/pyproject.toml tools/oracle
~~~

check.py verifies SPDX coverage, exact dependency pins, the known mpmath hash,
and byte-for-byte agreement between the generator and committed fixture.

## Generator modes

Print the canonical fixture without writing:

~~~sh
.oracle-venv/bin/python tools/oracle/oracle.py
~~~

Verify the committed fixture:

~~~sh
.oracle-venv/bin/python tools/oracle/oracle.py --check
~~~

Regenerate after a reviewed contract change:

~~~sh
.oracle-venv/bin/python tools/oracle/oracle.py --write
git diff -- tests/fixtures/oracle_v1.txt
~~~

The write mode replaces the committed fixture. Use it only when the pull
request changes a formula, primary source, declared precision, generator
version, or justified tolerance. Never regenerate expected output solely
because a Rust value changed. Review the textual fixture diff before running
Rust tests.

## Precision and algorithms

The generator records:

- 100 decimal working digits;
- round-to-nearest mpmath/libmp arithmetic;
- 70-significant-digit expected-value strings;
- root target width 10^-60;
- 4,096 Chebyshev–Gauss scan points per compactified MM exterior domain;
- MM local-refinement target width 10^-50;
- evaluation count, compact domains, and a non-certificate search-error
  estimate.

Root anchors use sign-preserving bisection for left/right Fukasawa stationary
roots and left/right G2 roots. The MM exterior search samples both h=1/ell
domains with Chebyshev–Gauss nodes, then applies golden-section refinement only
around each domain's best sampled neighborhood. It does not assume global
unimodality and explicitly records its non-certificate semantics.

## Coverage

The fixture currently covers:

- Raw w, first derivative, second derivative, and g;
- log-strike density;
- Raw-to-Jump-Wings coordinates;
- modified-power phi and SSVI total variance;
- Heston-like phi at cancellation-sensitive small arguments;
- Fukasawa endpoints, G2 roots, sigma_star, and argmax anchors for a symmetric
  Martini–Mingone case;
- the published Axel Vogt negative-g example;
- flat-smile density;
- extreme finite Raw and SSVI inputs;
- overflow-resistant log-moneyness from a large/small strike-forward ratio.

Coverage is intentionally selective. Public Rust unit, integration, property,
published-source, and adversarial tests remain responsible for error variants,
state transitions, aggregation, and API semantics.

## Fixture format

The UTF-8 line-oriented format has four record classes:

    meta|key|value
    source|identifier|citation-or-scope
    case|operation|name|arguments|expected|abs_tol|rel_tol|ulps|source
    root|name|lower|upper|width|residual|source

Arguments and expected values are decimal strings. Each ordinary case declares
absolute, relative, and ULP tolerances; the Rust harness applies the tolerance
policy appropriate to the operation. Root records retain their bracket rather
than collapsing evidence to one guessed scalar.

Adding a record requires a stable operation identifier, descriptive case name,
decimal inputs, primary source identifier, and tolerance justified by the
binary64 evaluation path. Keep parsing backward-compatible within an internal
format version or increment that version deliberately.

## Adding a case

1. Identify a public contract or numerical regression not adequately covered.
2. Cite the primary formula or mark an IEEE-754 regression scope.
3. Add independent decimal-string evaluation in oracle.py.
4. Add generator-level invariants in test_oracle.py when the algorithm changes.
5. Regenerate and review the fixture diff.
6. Add or extend the Rust consumer assertion.
7. Run the Python and Rust gates.
8. Update MATH.md traceability when formula coverage changes.

Avoid findroot as a source of unrecorded initial-guess behavior. Do not use
mpmath's experimental interval context as a certificate. If a new operation
requires numerical optimization, record its searched domain, work count,
termination, uncertainty estimate, and explicitly bounded conclusion.

## Troubleshooting

- Fixture drift means the generated bytes differ. Inspect the generator,
  dependency/version, decimal formatting, and fixture diff; do not immediately
  use --write.
- A missing wheel or hash mismatch is a supply-chain failure. Do not install an
  unpinned substitute into the verification environment.
- A Rust-only mismatch may indicate binary64 stability or an incorrectly tight
  tolerance. Reduce the case and compare intermediate formulas before changing
  tolerance.
- A Python-only mismatch may indicate an environment or generator change.
  Verify pins and rerun test_oracle.py.

See [THIRD_PARTY.md](THIRD_PARTY.md) for the environment audit and
[CONTRIBUTING.md](../../CONTRIBUTING.md) for review requirements.

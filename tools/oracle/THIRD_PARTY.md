<!-- Copyright 2026 Regit.io — Nicolas Koenig -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Oracle environment audit

The external oracle environment contains one arithmetic dependency and one
development-only source tool:

| Package | Version | Role | License | Artifact verification |
| --- | ---: | --- | --- | --- |
| [mpmath](https://pypi.org/project/mpmath/1.4.1/) | 1.4.1 | arbitrary-precision fixture arithmetic | BSD-3-Clause | universal wheel SHA-256 dc4f0ea2304480d4a9a48a94c1020571558ade522b44a6912efac63a586e140f |
| [Ruff](https://pypi.org/project/ruff/0.15.22/) | 0.15.22 | Python linting and format verification | MIT | exact version; platform-specific wheel selected by pip |

## mpmath

requirements.lock:

- exact-pins version 1.4.1;
- permits binary wheels only;
- requires the recorded SHA-256;
- excludes dependency resolution to another version or artifact.

The universal wheel hash was independently verified before being recorded.
mpmath performs all oracle arithmetic, so a version or hash update is a
correctness-fixture change: review release notes, license, artifact provenance,
and regenerated decimal output in the same pull request.

## Ruff

requirements-dev.txt exact-pins Ruff 0.15.22. Ruff publishes
platform-specific wheels, so a single cross-platform wheel hash is not placed
in the arithmetic lock. It reads Python sources for lint/format checks and
does not import into oracle.py or participate in expected-value generation.

A Ruff update should be isolated from formula changes where practical. Review
its license and resulting source-format diff.

## Isolation from Rust

Neither package is a Cargo dependency. Neither is used by:

- the Rust library or build scripts;
- Rust unit, integration, published, property, or doc tests;
- examples or Criterion benchmark execution;
- a shipped binary or WASM artifact.

The packages exist only in a developer/CI virtual environment used to generate
or verify committed text fixtures. Their presence does not change the crate's
zero normal/build dependency contract.

## Audit procedure

From the repository root:

~~~sh
python3 -m venv .oracle-venv
.oracle-venv/bin/python -m pip install --require-hashes \
  -r tools/oracle/requirements.lock
.oracle-venv/bin/python -m pip install \
  -r tools/oracle/requirements-dev.txt
.oracle-venv/bin/python tools/oracle/check.py
~~~

check.py verifies the expected exact pins and known mpmath hash in addition to
SPDX coverage and fixture drift. CI repeats installation in a fresh virtual
environment.

When updating a package:

1. verify the official project release and license;
2. obtain the artifact from the configured package index;
3. calculate and independently compare its digest;
4. update the appropriate exact pin;
5. rerun oracle tests and no-write fixture verification;
6. inspect any regenerated fixture byte by byte;
7. document the change in CHANGELOG.md when it affects released verification
   policy.

Do not disable hash checking, accept an sdist fallback, or install an unpinned
arithmetic package to make CI pass.

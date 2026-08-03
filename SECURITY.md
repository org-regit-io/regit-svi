<!-- Copyright 2026 Regit.io — Nicolas Koenig -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Security policy

## Supported versions

| Version | Security support |
| --- | --- |
| 2.0.x | Yes; current stable line |
| 1.x | Critical security and numerical-correctness fixes |
| Earlier versions | No |

Support here means investigation and, when warranted, a coordinated patch. It
does not extend the compatibility promises made by Semantic Versioning.

## Report privately

Do not open a public issue for a suspected vulnerability or an exploitable
numerical defect. Email **nicolas.koenig@regit.io** with:

- the affected version, target, and toolchain;
- a minimal reproducer or input parameters;
- observed and expected behavior;
- any evidence of downstream pricing, risk, denial-of-service, or
  supply-chain impact;
- whether the issue is already public and any disclosure deadline.

If encrypted reporting is required, ask for a current encryption key before
sending sensitive material. We aim to acknowledge a complete report within 48
hours, then coordinate scope, remediation, and disclosure with the reporter.
Do not include production credentials, client data, or proprietary market data
in the reproducer.

## Security and correctness scope

regit-svi is an in-process mathematical library. It performs no networking,
file I/O, authentication, dynamic loading, or process execution. The shipped
library has zero normal and build dependencies and forbids unsafe Rust.

Its principal risk is integrity: a conversion, calibration, density, or
arbitrage-classification error may cause a downstream system to misprice an
option or accept a surface outside its risk policy. We treat the following as
security-relevant:

- a false negative that claims freedom from arbitrage beyond the evidence
  actually established;
- a theorem boundary implemented with the wrong strictness or domain;
- memory exhaustion, excessive work, panic, or non-termination on untrusted
  finite input;
- a reproducible numerical result outside documented error/tolerance policy;
- parameter validation that permits invalid public model state;
- fixture, package, release, or dependency-chain tampering;
- unsafe code or an undeclared normal/build/runtime dependency.

A clean bounded scan is documented as bounded evidence, and a failed
sufficient SSVI condition is documented as indeterminate. Reports that ignore
those published semantics are integration bugs rather than library
vulnerabilities unless the library itself mislabels the result.

## Numerical reports

The fastest useful numerical report contains decimal input strings and:

1. Raw, Jump-Wings, SSVI, quote, or term-structure parameters and their units;
2. requested and effective scan/integration domains;
3. configuration, tolerance, iteration limit, and initialization policy;
4. ArbitrageStatus, ArbitrageEvidence, margin, witness, and optimizer
   termination;
5. architecture, operating system, rustc version, optimization profile, and
   whether fused multiply-add behavior differs;
6. an independent high-precision comparison when available.

The repository's mpmath oracle is suitable for minimizing a reproducer, but it
is not a formal proof system. See [MATH.md](MATH.md) for theorem and
finite-precision boundaries.

## Dependency and release controls

CI checks the empty normal/build Cargo graph separately from development
dependencies. The complete development graph is audited with cargo-deny;
cargo-shear checks declared use; Rust documentation is warning-clean; the
library MSRV and WASM target are built independently; and package contents are
inspected before release.

The Python oracle is external development tooling. Its correctness dependency
is installed from a hash-pinned lock file, while its exact-pinned formatter and
linter never participate in fixture arithmetic. Oracle packages cannot enter
the Rust runtime graph.

## Disclosure

Please allow reasonable time to verify the report, prepare supported-version
fixes, and publish coordinated release notes. We credit reporters who request
credit and otherwise keep identities confidential. We may publish enough
technical detail to help users assess exposure after a fix is available.

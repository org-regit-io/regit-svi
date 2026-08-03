#!/usr/bin/env python3
# Copyright 2026 Regit.io — Nicolas Koenig
# SPDX-License-Identifier: Apache-2.0
"""Generate and verify independent arbitrary-precision SVI fixtures."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mpmath import mp, mpf

GENERATOR_VERSION = "2.0.0"
DECIMAL_DIGITS = 100
ROOT_WIDTH = "1e-60"
SEARCH_POINTS = 4096
SEARCH_WIDTH = "1e-50"
FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "oracle_v1.txt"

SOURCES = {
    "GJ2014": (
        "Gatheral-Jacquier, Arbitrage-free SVI volatility surfaces, "
        "Quantitative Finance 14(1), 2014; DOI=10.1080/14697688.2013.819986"
    ),
    "MM2022": (
        "Martini-Mingone, No arbitrage SVI, 2022; symmetric normalized "
        "root and critical-sigma anchors"
    ),
    "BL1978": (
        "Breeden-Litzenberger, Prices of State-Contingent Claims, Journal of Business 51(4), 1978"
    ),
    "IEEE754": "binary64 finite-intermediate and ratio-overflow regressions",
}


def scalar(text: str) -> mpf:
    """Construct an arbitrary-precision value exclusively from decimal text."""

    return mp.mpf(text)


@dataclass(frozen=True)
class Raw:
    """Independent arbitrary-precision Raw SVI representation."""

    a: mpf
    b: mpf
    rho: mpf
    m: mpf
    sigma: mpf

    def values(self, k: mpf) -> tuple[mpf, mpf, mpf]:
        u = k - self.m
        radial = mp.sqrt(u * u + self.sigma * self.sigma)
        w = self.a + self.b * (self.rho * u + radial)
        wp = self.b * (self.rho + u / radial)
        wpp = self.b * self.sigma * self.sigma / radial**3
        return w, wp, wpp


@dataclass(frozen=True)
class RootBracket:
    """A verified sign-changing bracket produced by deterministic bisection."""

    lower: mpf
    upper: mpf
    residual: mpf

    @property
    def midpoint(self) -> mpf:
        return (self.lower + self.upper) / 2

    @property
    def width(self) -> mpf:
        return self.upper - self.lower


@dataclass(frozen=True)
class MmSearch:
    """Non-certified high-precision search metadata for the MM objective."""

    sigma_star: mpf
    argmax_ell: mpf
    domains_h: tuple[tuple[mpf, mpf], tuple[mpf, mpf]]
    evaluations: int
    error_estimate: mpf


def bisect(function: Callable[[mpf], mpf], lower: mpf, upper: mpf) -> RootBracket:
    """Narrow a verified sign-changing bracket without using ``findroot``."""

    f_lower = function(lower)
    f_upper = function(upper)
    if not (mp.isfinite(f_lower) and mp.isfinite(f_upper)):
        raise ValueError("root bracket endpoints must evaluate finitely")
    if mp.sign(f_lower) == mp.sign(f_upper):
        raise ValueError("root bracket must change sign")
    target_width = scalar(ROOT_WIDTH)
    for _ in range(512):
        if upper - lower <= target_width:
            break
        midpoint = (lower + upper) / 2
        f_midpoint = function(midpoint)
        if not mp.isfinite(f_midpoint):
            raise ValueError("root bisection produced a non-finite residual")
        if f_midpoint == 0:
            return RootBracket(midpoint, midpoint, scalar("0"))
        if mp.sign(f_lower) == mp.sign(f_midpoint):
            lower = midpoint
            f_lower = f_midpoint
        else:
            upper = midpoint
            f_upper = f_midpoint
    if mp.sign(function(lower)) == mp.sign(function(upper)):
        raise ValueError("root bracket invariant was lost")
    return RootBracket(lower, upper, abs(function((lower + upper) / 2)))


def raw_g(raw: Raw, k: mpf) -> mpf:
    """Gatheral-Jacquier density factor, equation (2.2)."""

    w, wp, wpp = raw.values(k)
    first = (1 - k * wp / (2 * w)) ** 2
    second = (wp / 2) ** 2 * (1 / w + scalar("0.25"))
    return first - second + wpp / 2


def density(raw: Raw, k: mpf) -> mpf:
    """Log-strike risk-neutral density from g and Black d-minus."""

    w, _, _ = raw.values(k)
    d_minus = -k / mp.sqrt(w) - mp.sqrt(w) / 2
    return raw_g(raw, k) / mp.sqrt(2 * mp.pi * w) * mp.exp(-(d_minus**2) / 2)


def raw_to_jw(raw: Raw, maturity: mpf) -> tuple[mpf, ...]:
    """Gatheral-Jacquier Raw-to-Jump-Wings map, Section 3.2."""

    w0, _, _ = raw.values(scalar("0"))
    sqrt_w0 = mp.sqrt(w0)
    root_m = mp.sqrt(raw.m * raw.m + raw.sigma * raw.sigma)
    w_min = raw.a + raw.b * raw.sigma * mp.sqrt(1 - raw.rho * raw.rho)
    return (
        w0 / maturity,
        raw.b / (2 * sqrt_w0) * (raw.rho - raw.m / root_m),
        raw.b / sqrt_w0 * (1 - raw.rho),
        raw.b / sqrt_w0 * (1 + raw.rho),
        w_min / maturity,
    )


def power_phi(eta: mpf, gamma: mpf, theta: mpf) -> mpf:
    return eta / (mp.power(theta, gamma) * mp.power(1 + theta, 1 - gamma))


def heston_phi(lam: mpf, theta: mpf) -> mpf:
    x = lam * theta
    return (x + mp.expm1(-x)) / (x * x)


def ssvi_w(rho: mpf, phi: mpf, theta: mpf, k: mpf) -> mpf:
    pk = phi * k
    radial = mp.sqrt((pk + rho) ** 2 + 1 - rho * rho)
    return theta / 2 * (1 + rho * pk + radial)


def normalized_values(raw: Raw, ell: mpf) -> tuple[mpf, mpf, mpf, mpf]:
    alpha = raw.a / raw.sigma
    radial = mp.sqrt(ell * ell + 1)
    n_value = alpha + raw.b * (raw.rho * ell + radial)
    n_prime = raw.b * (raw.rho + ell / radial)
    n_double_prime = raw.b / radial**3
    g2 = n_double_prime - n_prime * n_prime / (2 * n_value)
    return n_value, n_prime, n_double_prime, g2


def mm_objective(raw: Raw, ell: mpf) -> mpf:
    """Martini-Mingone exterior objective ``-G2/(2*G1)``."""

    n_value, n_prime, _, g2 = normalized_values(raw, ell)
    mu = raw.m / raw.sigma
    plus = 1 - n_prime * ((ell + mu) / (2 * n_value) + scalar("0.25"))
    minus = 1 - n_prime * ((ell + mu) / (2 * n_value) - scalar("0.25"))
    return max(scalar("0"), -g2 / (2 * plus * minus))


def _golden_maximum(
    function: Callable[[mpf], mpf], lower: mpf, upper: mpf
) -> tuple[mpf, mpf, int, mpf]:
    """Refine a sampled local maximum without assuming global unimodality."""

    ratio = (mp.sqrt(5) - 1) / 2
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)
    f_left = function(left)
    f_right = function(right)
    evaluations = 2
    target = scalar(SEARCH_WIDTH)
    for _ in range(256):
        if upper - lower <= target:
            break
        if f_left < f_right:
            lower = left
            left = right
            f_left = f_right
            right = lower + ratio * (upper - lower)
            f_right = function(right)
        else:
            upper = right
            right = left
            f_right = f_left
            left = upper - ratio * (upper - lower)
            f_left = function(left)
        evaluations += 1
    midpoint = (lower + upper) / 2
    value = function(midpoint)
    return midpoint, value, evaluations + 1, upper - lower


def mm_search(raw: Raw, g2_left: RootBracket, g2_right: RootBracket) -> MmSearch:
    """Search both compactified exterior wings at arbitrary precision.

    A Chebyshev-Gauss scan supplies global coverage on each compact ``h=1/ell``
    interval. Golden-section refinement is applied only around the best sampled
    point. This is deliberately a numerical cross-check, not a proof that the
    unobserved objective has no larger maximum.
    """

    domains = (
        (1 / g2_left.midpoint, scalar("0")),
        (scalar("0"), 1 / g2_right.midpoint),
    )
    best_value = scalar("-inf")
    best_ell = scalar("nan")
    evaluations = 0
    error_estimate = scalar("inf")
    for domain_lower, domain_upper in domains:
        # Gauss nodes exclude h=0, so every objective evaluation maps to a
        # finite ell. Sorting gives neighboring points for local refinement.
        center = (domain_lower + domain_upper) / 2
        radius = (domain_upper - domain_lower) / 2
        nodes = sorted(
            center + radius * mp.cos(mp.pi * (2 * index + 1) / (2 * SEARCH_POINTS))
            for index in range(SEARCH_POINTS)
        )
        values = [mm_objective(raw, 1 / h_value) for h_value in nodes]
        evaluations += len(nodes)
        index = max(range(len(values)), key=values.__getitem__)
        bracket_lower = domain_lower if index == 0 else nodes[index - 1]
        bracket_upper = domain_upper if index + 1 == len(nodes) else nodes[index + 1]
        # The compactified endpoint h=0 is never evaluated; if the scan chose
        # an edge node, retain a finite interior bracket.
        if bracket_lower == 0:
            bracket_lower = nodes[index]
        if bracket_upper == 0:
            bracket_upper = nodes[index]

        def compact_objective(h_value: mpf) -> mpf:
            return mm_objective(raw, 1 / h_value)

        argmax_h, refined, local_evaluations, final_width = _golden_maximum(
            compact_objective, bracket_lower, bracket_upper
        )
        evaluations += local_evaluations
        local_error = abs(refined - values[index]) + final_width * (1 + abs(refined))
        if refined > best_value:
            best_value = refined
            best_ell = 1 / argmax_h
            error_estimate = local_error
    return MmSearch(best_value, best_ell, domains, evaluations, error_estimate)


def mm_brackets(raw: Raw) -> tuple[RootBracket, RootBracket, RootBracket, RootBracket]:
    def h_minus(ell: mpf) -> mpf:
        n_value, n_prime, n_double_prime, _ = normalized_values(raw, ell)
        return n_prime**2 * (1 + n_prime / 2) - 2 * n_value * n_double_prime

    def h_plus(ell: mpf) -> mpf:
        n_value, n_prime, n_double_prime, _ = normalized_values(raw, ell)
        return n_prime**2 * (1 - n_prime / 2) - 2 * n_value * n_double_prime

    def g2(ell: mpf) -> mpf:
        return normalized_values(raw, ell)[3]

    return (
        bisect(h_minus, scalar("-4"), scalar("-1e-30")),
        bisect(h_plus, scalar("1e-30"), scalar("4")),
        bisect(g2, scalar("-4"), scalar("-1e-30")),
        bisect(g2, scalar("1e-30"), scalar("4")),
    )


def number(value: mpf) -> str:
    """Return a deterministic 70-significant-digit decimal string."""

    return mp.nstr(value, 70, strip_zeros=True).lower()


def case(
    operation: str,
    name: str,
    arguments: tuple[mpf, ...],
    expected: mpf,
    absolute_tolerance: str,
    relative_tolerance: str,
    ulps: int,
    source: str,
) -> str:
    arguments_text = ",".join(number(value) for value in arguments)
    return "|".join(
        (
            "case",
            operation,
            name,
            arguments_text,
            number(expected),
            absolute_tolerance,
            relative_tolerance,
            str(ulps),
            source,
        )
    )


def root_record(name: str, bracket: RootBracket, source: str) -> str:
    return "|".join(
        (
            "root",
            name,
            number(bracket.lower),
            number(bracket.upper),
            number(bracket.width),
            number(bracket.residual),
            source,
        )
    )


def generate() -> str:
    """Return the complete canonical fixture at scoped precision."""

    with mp.workdps(DECIMAL_DIGITS):
        lines = [
            "# Copyright 2026 Regit.io — Nicolas Koenig",
            "# SPDX-License-Identifier: Apache-2.0",
            "# Generated by tools/oracle/oracle.py; review provenance before --write.",
            "meta|format|regit-svi-mpmath-oracle-v2",
            f"meta|generator_version|{GENERATOR_VERSION}",
            "meta|mpmath_version|1.4.1",
            f"meta|decimal_digits|{DECIMAL_DIGITS}",
            "meta|rounding|mpmath-libmp-round-nearest",
            f"meta|root_target_width|{ROOT_WIDTH}",
            f"meta|mm_search_points_per_domain|{SEARCH_POINTS}",
            f"meta|mm_search_target_width|{SEARCH_WIDTH}",
            "meta|mm_search_semantics|numerical-cross-check-not-global-certificate",
        ]
        lines.extend(f"source|{key}|{value}" for key, value in SOURCES.items())

        reference = Raw(*map(scalar, ("0.04", "0.4", "-0.3", "0.05", "0.15")))
        k = scalar("0.12")
        raw_args = (reference.a, reference.b, reference.rho, reference.m, reference.sigma, k)
        w, wp, wpp = reference.values(k)
        for operation, expected in (
            ("raw.w", w),
            ("raw.wp", wp),
            ("raw.wpp", wpp),
            ("raw.g", raw_g(reference, k)),
            ("raw.density", density(reference, k)),
        ):
            lines.append(
                case(operation, "reference", raw_args, expected, "1e-14", "3e-14", 32, "GJ2014")
            )

        jw_args = (*raw_args[:5], scalar("1.5"))
        for suffix, expected in zip(
            ("v", "psi", "p", "c", "vtilde"), raw_to_jw(reference, scalar("1.5"))
        ):
            lines.append(
                case(f"jw.{suffix}", "reference", jw_args, expected, "1e-14", "3e-14", 32, "GJ2014")
            )

        rho, eta, gamma, theta, strike = map(scalar, ("-0.3", "0.5", "0.5", "0.04", "0.12"))
        phi = power_phi(eta, gamma, theta)
        power_args = (rho, eta, gamma, theta, strike)
        lines.append(
            case("ssvi.power.phi", "reference", power_args, phi, "1e-14", "3e-14", 32, "GJ2014")
        )
        lines.append(
            case(
                "ssvi.power.w",
                "reference",
                power_args,
                ssvi_w(rho, phi, theta, strike),
                "1e-14",
                "3e-14",
                32,
                "GJ2014",
            )
        )

        for theta_text in ("1e-4", "1e-8", "1e-12"):
            small_theta = scalar(theta_text)
            lines.append(
                case(
                    "ssvi.heston.phi",
                    f"theta_{theta_text}",
                    (scalar("1"), small_theta),
                    heston_phi(scalar("1"), small_theta),
                    "2e-15",
                    "5e-15",
                    24,
                    "GJ2014",
                )
            )

        symmetric = Raw(*map(scalar, ("0.01", "0.5", "0", "0", "0.1")))
        stationary_left, stationary_right, g2_left, g2_right = mm_brackets(symmetric)
        search = mm_search(symmetric, g2_left, g2_right)
        lines.extend(
            (
                "meta|mm_search_domains_h|"
                + ",".join(
                    f"[{number(lower)},{number(upper)}]" for lower, upper in search.domains_h
                ),
                f"meta|mm_search_evaluations|{search.evaluations}",
                f"meta|mm_search_error_estimate|{number(search.error_estimate)}",
            )
        )
        for name, bracket in (
            ("mm.stationary.left", stationary_left),
            ("mm.stationary.right", stationary_right),
            ("mm.g2.left", g2_left),
            ("mm.g2.right", g2_right),
        ):
            lines.append(root_record(name, bracket, "MM2022"))
        n_left, np_left, _, _ = normalized_values(symmetric, stationary_left.midpoint)
        n_right, np_right, _, _ = normalized_values(symmetric, stationary_right.midpoint)
        lower = 2 * n_left * (1 / np_left + scalar("0.25")) - stationary_left.midpoint
        upper = 2 * n_right * (1 / np_right - scalar("0.25")) - stationary_right.midpoint
        mm_args = (symmetric.a, symmetric.b, symmetric.rho, symmetric.m, symmetric.sigma)
        for operation, expected, tolerance in (
            ("mm.fukasawa.lower", lower, "2e-9"),
            ("mm.fukasawa.upper", upper, "2e-9"),
            ("mm.g2.left", g2_left.midpoint, "2e-9"),
            ("mm.g2.right", g2_right.midpoint, "2e-9"),
            ("mm.sigma_star", search.sigma_star, "2e-8"),
            ("mm.argmax_abs", abs(search.argmax_ell), "2e-4"),
        ):
            lines.append(
                case(operation, "symmetric", mm_args, expected, tolerance, "0", 0, "MM2022")
            )

        vogt = Raw(*map(scalar, ("-0.0410", "0.1331", "0.3060", "0.3586", "0.4153")))
        for name, point in (
            ("atm", scalar("0")),
            ("negative_08", scalar("0.8")),
            ("negative_10", scalar("1")),
        ):
            arguments = (vogt.a, vogt.b, vogt.rho, vogt.m, vogt.sigma, point)
            lines.append(
                case(
                    "raw.g",
                    f"vogt_{name}",
                    arguments,
                    raw_g(vogt, point),
                    "2e-14",
                    "3e-14",
                    48,
                    "GJ2014",
                )
            )

        flat = Raw(*map(scalar, ("0.04", "0", "0", "0", "1")))
        flat_args = (flat.a, flat.b, flat.rho, flat.m, flat.sigma, scalar("0"))
        lines.append(
            case(
                "raw.density",
                "flat_atm",
                flat_args,
                density(flat, scalar("0")),
                "2e-14",
                "3e-14",
                32,
                "BL1978",
            )
        )

        extreme = Raw(*map(scalar, ("0.04", "1e-308", "0", "0", "1")))
        extreme_k = scalar("1e308")
        extreme_args = (extreme.a, extreme.b, extreme.rho, extreme.m, extreme.sigma, extreme_k)
        lines.append(
            case(
                "raw.w",
                "extreme_finite",
                extreme_args,
                extreme.values(extreme_k)[0],
                "1e-15",
                "3e-15",
                16,
                "IEEE754",
            )
        )
        near_rho = scalar("-0.9999999999999997779553950749686919152736663818359375")
        near_wing = Raw(scalar("0"), scalar("1"), near_rho, scalar("0"), scalar("1"))
        near_k = scalar("1e8")
        near_args = (
            near_wing.a,
            near_wing.b,
            near_wing.rho,
            near_wing.m,
            near_wing.sigma,
            near_k,
        )
        for operation, expected in (
            ("raw.w", near_wing.values(near_k)[0]),
            ("raw.wp", near_wing.values(near_k)[1]),
        ):
            lines.append(
                case(
                    operation,
                    "near_monotone_wing",
                    near_args,
                    expected,
                    "1e-23",
                    "2e-15",
                    8,
                    "IEEE754",
                )
            )

        near_theta = scalar("0.04")
        near_lambda = scalar("1")
        near_phi = heston_phi(near_lambda, near_theta)
        near_ssvi_k = near_k / near_phi
        lines.append(
            case(
                "ssvi.heston.w",
                "near_monotone_wing",
                (near_rho, near_lambda, near_theta, near_ssvi_k),
                ssvi_w(near_rho, near_phi, near_theta, near_ssvi_k),
                "1e-23",
                "3e-14",
                32,
                "IEEE754",
            )
        )
        heston_args = (scalar("0"), scalar("1"), scalar("0.04"), extreme_k)
        extreme_phi = heston_phi(heston_args[1], heston_args[2])
        lines.append(
            case(
                "ssvi.heston.w",
                "extreme_finite",
                heston_args,
                ssvi_w(heston_args[0], extreme_phi, heston_args[2], heston_args[3]),
                "0",
                "3e-14",
                64,
                "IEEE754",
            )
        )
        log_args = (scalar("1e308"), scalar("1e-308"))
        lines.append(
            case(
                "market.log_moneyness",
                "extreme_ratio",
                log_args,
                mp.log(log_args[0]) - mp.log(log_args[1]),
                "2e-13",
                "2e-15",
                8,
                "IEEE754",
            )
        )
        return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail on fixture drift without writing")
    mode.add_argument("--write", action="store_true", help="replace the reviewed fixture")
    arguments = parser.parse_args()
    generated = generate()
    if arguments.check:
        try:
            current = FIXTURE.read_text(encoding="utf-8")
        except FileNotFoundError:
            print(f"missing oracle fixture: {FIXTURE}", file=sys.stderr)
            return 1
        if current != generated:
            print("oracle fixture drift; review before using --write", file=sys.stderr)
            return 1
        print(f"oracle fixture verified: generator={GENERATOR_VERSION}, dps={DECIMAL_DIGITS}")
        return 0
    if arguments.write:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(generated, encoding="utf-8")
        print(f"wrote {FIXTURE}")
        return 0
    sys.stdout.write(generated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

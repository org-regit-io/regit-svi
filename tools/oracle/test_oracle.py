# Copyright 2026 Regit.io — Nicolas Koenig
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the independent fixture generator."""

from __future__ import annotations

import unittest

import oracle
from mpmath import mp


class OracleTests(unittest.TestCase):
    """Verify deterministic generation and bracket invariants."""

    def test_generation_is_deterministic(self) -> None:
        self.assertEqual(oracle.generate(), oracle.generate())

    def test_mm_bisection_brackets_retain_a_sign_change(self) -> None:
        with mp.workdps(oracle.DECIMAL_DIGITS):
            raw = oracle.Raw(*map(oracle.scalar, ("0.01", "0.5", "0", "0", "0.1")))
            brackets = oracle.mm_brackets(raw)
            self.assertEqual(len(brackets), 4)
            for bracket in brackets:
                self.assertLessEqual(bracket.width, oracle.scalar(oracle.ROOT_WIDTH))
                self.assertTrue(mp.isfinite(bracket.residual))

    def test_small_x_heston_value_is_stable(self) -> None:
        with mp.workdps(oracle.DECIMAL_DIGITS):
            value = oracle.heston_phi(oracle.scalar("1"), oracle.scalar("1e-30"))
            self.assertLess(abs(value - oracle.scalar("0.5")), oracle.scalar("1e-29"))

    def test_mm_search_is_computed_and_parameter_sensitive(self) -> None:
        with mp.workdps(oracle.DECIMAL_DIGITS):
            raw = oracle.Raw(*map(oracle.scalar, ("0.01", "0.5", "0", "0", "0.1")))
            brackets = oracle.mm_brackets(raw)
            baseline = oracle.mm_search(raw, brackets[2], brackets[3])
            perturbed = oracle.Raw(*map(oracle.scalar, ("0.0101", "0.5", "0", "0", "0.1")))
            perturbed_brackets = oracle.mm_brackets(perturbed)
            changed = oracle.mm_search(perturbed, perturbed_brackets[2], perturbed_brackets[3])
            self.assertTrue(mp.isfinite(baseline.sigma_star))
            self.assertGreater(baseline.evaluations, 2 * oracle.SEARCH_POINTS)
            self.assertNotEqual(baseline.sigma_star, changed.sigma_star)

    def test_fixture_records_non_certificate_search_metadata(self) -> None:
        generated = oracle.generate()
        self.assertIn("mm_search_semantics|numerical-cross-check-not-global-certificate", generated)
        self.assertIn("meta|mm_search_evaluations|", generated)
        self.assertNotIn('scalar("0.08273551367251096")', generated)


if __name__ == "__main__":
    unittest.main()

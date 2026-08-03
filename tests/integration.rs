// Copyright 2026 Regit.io — Nicolas Koenig
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for regit-svi.
//!
//! Structure:
//!   - mod golden        -- regression anchors against hand-computed values
//!   - mod roundtrip     -- Raw <-> JW and SSVI -> Raw conversion identities
//!   - mod arbitrage     -- known-bad / known-good slice oracle
//!   - mod density       -- risk-neutral density mass and positivity
//!   - mod calibration   -- synthetic-data parameter recovery
//!   - mod surface       -- multi-slice assembly and interpolation
//!   - mod properties    -- deterministic seeded invariants

#![allow(clippy::expect_used)] // Fixed test fixtures carry contextual expect messages.

mod support;

use regit_svi::calibration::{calibrate_slice, least_squares, quasi_explicit, surface as ssvi_cal};
use regit_svi::density::{density_report, risk_neutral_density};
use regit_svi::market::quote::Quote;
use regit_svi::no_arb::butterfly::{assess_raw, butterfly_scan, g};
use regit_svi::no_arb::calendar::calendar_scan;
use regit_svi::smile::conversion::{jw_to_raw, raw_to_jw, ssvi_to_raw};
use regit_svi::smile::raw::RawSvi;
use regit_svi::surface::interpolation::Surface;
use regit_svi::surface::ssvi::{Phi, Ssvi};
use regit_svi::{ArbitrageStatus, PhiFamily, SsviCalibration, SsviMaturity, TermStructure};
use support::{DeterministicRng, assert_close};

// ─── Tolerance constants ─────────────────────────────────────────────────────

const TIGHT: f64 = 1e-10;
const STANDARD: f64 = 1e-6;
const LOOSE: f64 = 1e-3;

// ─── Helpers ─────────────────────────────────────────────────────────────────

/// A representative valid raw SVI slice.
fn reference_slice() -> RawSvi {
    RawSvi::new(0.04, 0.4, -0.3, 0.05, 0.15).expect("valid test or documentation fixture")
}

/// Generates noise-free synthetic quotes from a raw slice.
fn synthetic(svi: &RawSvi, ks: &[f64]) -> Vec<Quote> {
    ks.iter()
        .map(|&k| {
            Quote::new(k, svi.total_variance(k), 1.0).expect("valid test or documentation fixture")
        })
        .collect()
}

// ─── Golden values ───────────────────────────────────────────────────────────

mod golden {
    use super::*;

    #[test]
    fn raw_total_variance_hand_computed() {
        // a=0.04, b=0.4, rho=0, m=0, sigma=0.1: w(0) = a + b*sigma.
        let svi =
            RawSvi::new(0.04, 0.4, 0.0, 0.0, 0.1).expect("valid test or documentation fixture");
        assert_close!(svi.total_variance(0.0), 0.08, epsilon = TIGHT);
        // Symmetric smile (rho = 0, m = 0).
        assert_close!(
            svi.total_variance(0.3),
            svi.total_variance(-0.3),
            epsilon = TIGHT
        );
    }

    #[test]
    fn raw_w_min_attained_at_k_min() {
        let svi = reference_slice();
        let km = svi.k_min();
        assert_close!(svi.w_prime(km), 0.0, epsilon = TIGHT);
        assert_close!(svi.w_min(), svi.total_variance(km), epsilon = TIGHT);
    }

    #[test]
    fn ssvi_slice_map_matches_closed_form() {
        // SSVI -> Raw slice map reproduces the SSVI total variance exactly.
        let ssvi = Ssvi::new(
            -0.3,
            Phi::modified_power_law(0.5, 0.5).expect("valid test or documentation fixture"),
        )
        .expect("valid test or documentation fixture");
        let raw = ssvi
            .slice_at(0.04)
            .expect("valid test or documentation fixture");
        for &k in &[-0.6, -0.2, 0.0, 0.2, 0.6] {
            assert_close!(
                raw.total_variance(k),
                ssvi.total_variance(k, 0.04),
                epsilon = TIGHT
            );
        }
    }

    #[test]
    fn g_for_flat_slice_is_one_at_atm() {
        // For b = 0 the slice is flat, so g(0) = 1 exactly.
        let flat =
            RawSvi::new(0.04, 0.0, 0.0, 0.0, 0.1).expect("valid test or documentation fixture");
        assert_close!(g(&flat, 0.0), 1.0, epsilon = TIGHT);
    }
}

// ─── Round-trip identities ───────────────────────────────────────────────────

mod roundtrip {
    use super::*;

    #[test]
    fn raw_jw_raw_is_identity() {
        for &t in &[0.25, 0.5, 1.0, 2.0, 5.0] {
            let raw = reference_slice();
            let back = jw_to_raw(&raw_to_jw(&raw, t).expect("valid test or documentation fixture"))
                .expect("valid test or documentation fixture");
            assert_close!(back.a(), raw.a(), epsilon = 1e-8);
            assert_close!(back.b(), raw.b(), epsilon = 1e-8);
            assert_close!(back.rho(), raw.rho(), epsilon = 1e-8);
            assert_close!(back.m(), raw.m(), epsilon = 1e-8);
            assert_close!(back.sigma(), raw.sigma(), epsilon = 1e-8);
        }
    }

    #[test]
    fn raw_jw_raw_preserves_total_variance() {
        let raw = RawSvi::new(0.045, 0.38, 0.25, -0.03, 0.14)
            .expect("valid test or documentation fixture");
        let back = jw_to_raw(&raw_to_jw(&raw, 1.5).expect("valid test or documentation fixture"))
            .expect("valid test or documentation fixture");
        for &k in &[-1.0, -0.4, 0.0, 0.4, 1.0] {
            assert_close!(
                back.total_variance(k),
                raw.total_variance(k),
                epsilon = 1e-8
            );
        }
    }

    #[test]
    fn ssvi_to_raw_matches_slice_at() {
        let ssvi = Ssvi::new(
            0.2,
            Phi::heston(2.0).expect("valid test or documentation fixture"),
        )
        .expect("valid test or documentation fixture");
        let via_convert = ssvi_to_raw(&ssvi, 0.05).expect("valid test or documentation fixture");
        let via_method = ssvi
            .slice_at(0.05)
            .expect("valid test or documentation fixture");
        assert_close!(via_convert.a(), via_method.a(), epsilon = TIGHT);
        assert_close!(via_convert.sigma(), via_method.sigma(), epsilon = TIGHT);
    }

    #[test]
    fn jw_no_preimage_is_rejected() {
        // A JW tuple with an extreme skew has |beta| > 1.
        let jw = regit_svi::smile::jump_wings::SviJw::new(0.04, 10.0, 0.3, 0.25, 0.035, 1.0)
            .expect("valid test or documentation fixture");
        assert!(jw_to_raw(&jw).is_err());
    }
}

// ─── Arbitrage oracle ────────────────────────────────────────────────────────

mod arbitrage {
    use super::*;

    #[test]
    fn benign_slice_has_no_detected_butterfly_violation() {
        let svi =
            RawSvi::new(0.04, 0.1, -0.2, 0.0, 0.3).expect("valid test or documentation fixture");
        let report = butterfly_scan(&svi, -1.0, 1.0).expect("finite diagnostic bounds");
        assert!(!report.violation_observed());
        assert!(report.min_g() > 0.0);
    }

    #[test]
    fn vogt_slice_has_butterfly_arbitrage() {
        // The Axel Vogt slice from Gatheral & Jacquier (2014), Section 2.2,
        // is a documented example of a raw SVI slice with butterfly arbitrage.
        let vogt = RawSvi::new(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
            .expect("valid test or documentation fixture");
        let report = butterfly_scan(&vogt, -1.5, 1.5).expect("finite diagnostic bounds");
        assert!(report.violation_observed(), "Vogt slice must be flagged");
        assert!(report.min_g() < 0.0);
        assert_eq!(
            assess_raw(&vogt, 1e-10).status(),
            regit_svi::ArbitrageStatus::ViolationDetected
        );
    }

    #[test]
    fn ordered_slices_are_calendar_free() {
        let early =
            RawSvi::new(0.03, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let late =
            RawSvi::new(0.07, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        assert!(
            !calendar_scan(&early, &late, -1.0, 1.0)
                .expect("finite diagnostic bounds")
                .violation_observed()
        );
    }

    #[test]
    fn crossing_slices_have_calendar_arbitrage() {
        // The longer-dated slice has lower ATM variance -> crossing.
        let early =
            RawSvi::new(0.07, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let late =
            RawSvi::new(0.03, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let report = calendar_scan(&early, &late, -1.0, 1.0).expect("finite diagnostic bounds");
        assert!(report.violation_observed());
        assert!(report.min_difference() < 0.0);
    }

    #[test]
    fn ssvi_theorem_42_implies_butterfly_free() {
        // An SSVI surface satisfying Theorem 4.2 yields butterfly-free slices.
        let ssvi = Ssvi::new(
            -0.3,
            Phi::modified_power_law(0.5, 0.5).expect("valid test or documentation fixture"),
        )
        .expect("valid test or documentation fixture");
        for &theta in &[0.01, 0.04, 0.09, 0.25] {
            assert_eq!(
                ssvi.butterfly_assessment_at(theta).status(),
                regit_svi::ArbitrageStatus::NoViolationDetected
            );
            let raw = ssvi
                .slice_at(theta)
                .expect("valid test or documentation fixture");
            assert!(
                !butterfly_scan(&raw, -1.5, 1.5)
                    .expect("finite diagnostic bounds")
                    .violation_observed(),
                "theta = {theta}"
            );
        }
    }
}

// ─── Risk-neutral density ────────────────────────────────────────────────────

mod density {
    use super::*;

    #[test]
    fn density_integrates_to_one_on_arbitrage_free_slice() {
        let svi =
            RawSvi::new(0.04, 0.05, -0.1, 0.0, 0.4).expect("valid test or documentation fixture");
        let report =
            density_report(&svi, -8.0, 8.0, 4000).expect("valid test or documentation fixture");
        assert!(!report.violation_observed());
        assert_close!(report.integral(), 1.0, epsilon = LOOSE);
    }

    #[test]
    fn density_is_negative_on_vogt_slice() {
        let vogt = RawSvi::new(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
            .expect("valid test or documentation fixture");
        let report =
            density_report(&vogt, -2.0, 2.0, 3000).expect("valid test or documentation fixture");
        assert!(report.violation_observed());
        assert!(report.min_density() < 0.0);
    }

    #[test]
    fn density_is_finite_everywhere() {
        let svi = reference_slice();
        for i in -50..=50 {
            let k = f64::from(i) * 0.1;
            assert!(
                risk_neutral_density(&svi, k)
                    .expect("valid test or documentation fixture")
                    .is_finite()
            );
        }
    }
}

// ─── Calibration recovery ────────────────────────────────────────────────────

mod calibration {
    use super::*;

    #[test]
    fn quasi_explicit_recovers_synthetic_parameters() {
        let truth = reference_slice();
        let ks = [-0.4, -0.25, -0.1, 0.0, 0.1, 0.25, 0.4];
        let quotes = synthetic(&truth, &ks);
        let fit = quasi_explicit::calibrate(&quotes).expect("valid test or documentation fixture");
        assert!(fit.rmse() < STANDARD, "rmse = {}", fit.rmse());
        for &k in &[-0.5, -0.2, 0.0, 0.2, 0.5] {
            assert_close!(
                fit.slice().total_variance(k),
                truth.total_variance(k),
                epsilon = LOOSE
            );
        }
    }

    #[test]
    fn levenberg_marquardt_polishes_synthetic_fit() {
        let truth =
            RawSvi::new(0.03, 0.35, 0.2, -0.02, 0.16).expect("valid test or documentation fixture");
        let ks = [-0.4, -0.2, -0.05, 0.05, 0.2, 0.4];
        let quotes = synthetic(&truth, &ks);
        let seed =
            RawSvi::new(0.04, 0.3, 0.1, 0.0, 0.2).expect("valid test or documentation fixture");
        let fit =
            least_squares::refine(&quotes, &seed).expect("valid test or documentation fixture");
        assert!(fit.rmse() < STANDARD, "rmse = {}", fit.rmse());
    }

    #[test]
    fn default_pipeline_recovers_and_reports_evidence() {
        let truth = reference_slice();
        let ks = [-0.4, -0.25, -0.1, 0.0, 0.1, 0.25, 0.4];
        let quotes = synthetic(&truth, &ks);
        let fit = calibrate_slice(&quotes).expect("valid test or documentation fixture");
        assert!(fit.rmse() < STANDARD);
        assert!(matches!(
            fit.arbitrage_assessment().status(),
            regit_svi::ArbitrageStatus::NoViolationDetected
        ));
    }

    #[test]
    fn calibration_degrades_gracefully_with_noise() {
        let truth = reference_slice();
        let ks = [-0.4, -0.25, -0.1, 0.0, 0.1, 0.25, 0.4];
        // Deterministic pseudo-noise via a small LCG.
        let mut state = 987_654_321_u64;
        let quotes: Vec<Quote> = ks
            .iter()
            .map(|&k| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let unit = f64::from(u32::try_from(state >> 40).unwrap_or(0)) / f64::from(u32::MAX);
                let noise = (unit - 0.5) * 2.0 * 5e-4;
                Quote::new(k, truth.total_variance(k) + noise, 1.0)
                    .expect("valid test or documentation fixture")
            })
            .collect();
        let fit = calibrate_slice(&quotes).expect("valid test or documentation fixture");
        assert!(fit.rmse() < LOOSE, "rmse = {}", fit.rmse());
    }

    #[test]
    fn ssvi_surface_calibration_recovers_truth() {
        let truth = Ssvi::new(
            -0.3,
            Phi::modified_power_law(0.5, 0.5).expect("valid test or documentation fixture"),
        )
        .expect("valid test or documentation fixture");
        let ks = [-0.3, -0.15, 0.0, 0.15, 0.3];
        let mats: Vec<SsviMaturity> = [(0.5, 0.02), (1.0, 0.04), (2.0, 0.07)]
            .iter()
            .map(|&(t, theta)| {
                SsviMaturity::new(
                    t,
                    theta,
                    ks.iter()
                        .map(|&k| {
                            Quote::new(k, truth.total_variance(k, theta), 1.0)
                                .expect("valid test or documentation fixture")
                        })
                        .collect(),
                )
                .expect("valid test or documentation fixture")
            })
            .collect();
        let fit: SsviCalibration = ssvi_cal::calibrate(&mats, PhiFamily::PowerLaw)
            .expect("valid test or documentation fixture");
        assert!(fit.rmse() < LOOSE, "rmse = {}", fit.rmse());
        assert_close!(fit.ssvi().rho(), -0.3, epsilon = 0.1);
    }

    #[test]
    fn calibration_rejects_insufficient_data() {
        let q = Quote::new(0.0, 0.04, 1.0).expect("valid test or documentation fixture");
        assert!(quasi_explicit::calibrate(&[q, q]).is_err());
        assert!(calibrate_slice(&[]).is_err());
    }
}

// ─── Surface assembly ────────────────────────────────────────────────────────

mod surface {
    use super::*;

    #[test]
    fn slice_surface_interpolates_linearly_in_w() {
        let s1 =
            RawSvi::new(0.02, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let s2 =
            RawSvi::new(0.06, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let surface = Surface::from_slices(vec![(1.0, s1), (3.0, s2)])
            .expect("valid test or documentation fixture");
        for &k in &[-0.3, 0.0, 0.3] {
            let mid = surface
                .total_variance(k, 2.0)
                .expect("positive finite maturity");
            let expect = 0.5 * (s1.total_variance(k) + s2.total_variance(k));
            assert_close!(mid, expect, epsilon = TIGHT);
        }
    }

    #[test]
    fn surface_recovers_knot_slices() {
        let s1 =
            RawSvi::new(0.02, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let s2 =
            RawSvi::new(0.06, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let surface = Surface::from_slices(vec![(1.0, s1), (3.0, s2)])
            .expect("valid test or documentation fixture");
        assert_close!(
            surface
                .total_variance(0.1, 1.0)
                .expect("positive finite maturity"),
            s1.total_variance(0.1),
            epsilon = TIGHT
        );
        assert_close!(
            surface
                .total_variance(0.1, 3.0)
                .expect("positive finite maturity"),
            s2.total_variance(0.1),
            epsilon = TIGHT
        );
    }

    #[test]
    fn surface_extrapolation_is_flat_in_vol() {
        let s =
            RawSvi::new(0.04, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let surface =
            Surface::from_slices(vec![(1.0, s)]).expect("valid test or documentation fixture");
        let v_short = surface
            .implied_vol(0.0, 0.25)
            .expect("valid test or documentation fixture");
        let v_long = surface
            .implied_vol(0.0, 4.0)
            .expect("valid test or documentation fixture");
        assert_close!(v_short, v_long, epsilon = TIGHT);
    }

    #[test]
    fn ssvi_surface_is_calendar_free() {
        let ssvi = Ssvi::new(
            -0.3,
            Phi::modified_power_law(0.5, 0.5).expect("valid test or documentation fixture"),
        )
        .expect("valid test or documentation fixture");
        let term = TermStructure::try_from(vec![(0.5, 0.02), (1.0, 0.04), (2.0, 0.08)])
            .expect("valid test or documentation fixture");
        let surface = Surface::from_ssvi(ssvi, term).expect("valid test or documentation fixture");
        assert!(
            surface
                .calendar_assessment(-0.5, 0.5)
                .expect("finite diagnostic bounds")
                .status()
                == ArbitrageStatus::NoViolationDetected
        );
    }

    #[test]
    fn ordered_slice_surface_passes_calendar_check() {
        let early =
            RawSvi::new(0.02, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let late =
            RawSvi::new(0.06, 0.3, -0.2, 0.0, 0.1).expect("valid test or documentation fixture");
        let surface = Surface::from_slices(vec![(0.5, early), (1.5, late)])
            .expect("valid test or documentation fixture");
        assert!(
            surface
                .calendar_assessment(-0.5, 0.5)
                .expect("finite diagnostic bounds")
                .status()
                == ArbitrageStatus::NoViolationDetected
        );
    }
}

// ─── Deterministic randomized invariants ────────────────────────────────────

mod properties {
    use super::*;
    use proptest::prelude::*;

    const RAW_PROPERTY_SEED: u64 = 0x5356_4932_0000_0001;
    const ROUNDTRIP_PROPERTY_SEED: u64 = 0x5356_4932_0000_0002;
    const SSVI_PROPERTY_SEED: u64 = 0x5356_4932_0000_0003;
    const CASES: usize = 512;

    fn random_slice(rng: &mut DeterministicRng) -> RawSvi {
        let b = rng.range(0.01, 1.5);
        let rho = rng.range(-0.9, 0.9);
        let sigma = rng.range(0.02, 0.6);
        let w_min = rng.range(0.001, 0.2);
        let a = w_min - b * sigma * (1.0 - rho * rho).sqrt();
        let m = rng.range(-0.5, 0.5);
        RawSvi::new(a, b, rho, m, sigma).expect("generated Raw fixture satisfies its domain")
    }

    fn raw_svi_strategy() -> impl Strategy<Value = RawSvi> {
        (
            0.01_f64..1.5,
            -0.9_f64..0.9,
            0.02_f64..0.6,
            0.001_f64..0.2,
            -0.5_f64..0.5,
        )
            .prop_map(|(b, rho, sigma, w_min, m)| {
                let a = w_min - b * sigma * (1.0 - rho * rho).sqrt();
                RawSvi::new(a, b, rho, m, sigma)
                    .expect("strategy constructs a finite Raw SVI slice with positive minimum")
            })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn generated_raw_variance_respects_analytic_minimum(
            slice in raw_svi_strategy(),
            k in -4.0_f64..4.0,
        ) {
            prop_assert!(slice.total_variance(k) >= slice.w_min() - 1e-12);
        }

        #[test]
        fn generated_regular_raw_slice_is_strictly_convex(
            slice in raw_svi_strategy(),
            k in -4.0_f64..4.0,
        ) {
            prop_assert!(slice.w_double_prime(k) > 0.0);
        }
    }

    #[test]
    fn raw_domain_and_convexity_hold_for_recorded_seed() {
        let mut rng = DeterministicRng::new(RAW_PROPERTY_SEED);
        for case in 0..CASES {
            let slice = random_slice(&mut rng);
            let k = rng.range(-3.0, 3.0);
            assert!(
                slice.total_variance(k) >= slice.w_min() - 1e-12,
                "seed={RAW_PROPERTY_SEED:#x}, case={case}"
            );
            assert!(
                slice.w_double_prime(k) > 0.0,
                "seed={RAW_PROPERTY_SEED:#x}, case={case}"
            );
        }
    }

    #[test]
    fn regular_raw_jump_wings_roundtrip_holds_for_recorded_seed() {
        let mut rng = DeterministicRng::new(ROUNDTRIP_PROPERTY_SEED);
        for case in 0..CASES {
            let mut slice = random_slice(&mut rng);
            if slice.m().abs() < 0.02 {
                slice = RawSvi::new(slice.a(), slice.b(), slice.rho(), 0.02, slice.sigma())
                    .expect("shifted generated Raw fixture remains valid");
            }
            let maturity = rng.range(0.1, 5.0);
            let k = rng.range(-1.0, 1.0);
            let jw = raw_to_jw(&slice, maturity)
                .expect("regular generated Raw fixture has Jump-Wings image");
            let back =
                jw_to_raw(&jw).expect("regular generated Jump-Wings fixture has Raw preimage");
            assert!(
                (back.total_variance(k) - slice.total_variance(k)).abs() < 1e-6,
                "seed={ROUNDTRIP_PROPERTY_SEED:#x}, case={case}"
            );
        }
    }

    #[test]
    fn theorem_42_slices_pass_bounded_scan_for_recorded_seed() {
        let mut rng = DeterministicRng::new(SSVI_PROPERTY_SEED);
        for case in 0..CASES {
            let rho = rng.range(-0.9, 0.9);
            let gamma = rng.range(0.1, 0.5);
            let x = 1.0 - 2.0 * gamma;
            let h_gamma = x.powf(x) / (2.0 - 2.0 * gamma).powf(2.0 - 2.0 * gamma);
            let c = 1.0 + rho.abs();
            let eta_max = (4.0 / c).min(2.0 / (c * h_gamma).sqrt());
            let eta = rng.range(0.05 * eta_max, 0.8 * eta_max);
            let theta = rng.range(0.005, 0.3);
            let phi = Phi::modified_power_law(eta, gamma)
                .expect("generated power-law fixture satisfies its domain");
            let ssvi = Ssvi::new(rho, phi).expect("generated SSVI fixture satisfies its domain");
            assert_eq!(
                ssvi.global_butterfly_assessment().status(),
                regit_svi::ArbitrageStatus::NoViolationDetected,
                "seed={SSVI_PROPERTY_SEED:#x}, case={case}"
            );
            let raw = ssvi
                .slice_at(theta)
                .expect("positive theta has a Raw slice");
            assert!(
                !butterfly_scan(&raw, -2.0, 2.0)
                    .expect("finite diagnostic bounds")
                    .violation_observed(),
                "seed={SSVI_PROPERTY_SEED:#x}, case={case}"
            );
        }
    }
}

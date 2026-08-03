// Copyright 2026 Regit.io — Nicolas Koenig
// SPDX-License-Identifier: Apache-2.0

//! Published anchors and adversarial end-to-end regression fixtures.

#![allow(clippy::expect_used)] // Fixed published fixtures use contextual expectations.

use regit_svi::calibration::quasi_explicit;
use regit_svi::density::risk_neutral_density;
use regit_svi::market::quote::Quote;
use regit_svi::no_arb::evidence::ArbitrageStatus;
use regit_svi::smile::raw::RawSvi;
use regit_svi::surface::ssvi::{Phi, Ssvi};

fn quotes(strikes: &[f64], variances: &[f64]) -> Vec<Quote> {
    strikes
        .iter()
        .zip(variances)
        .map(|(&k, &w)| Quote::new(k, w, 1.0).expect("published quote is finite and non-negative"))
        .collect()
}

fn assert_curve_fit(strikes: &[f64], variances: &[f64], tolerance: f64) {
    let fit = quasi_explicit::calibrate(&quotes(strikes, variances))
        .expect("published noise-free curve has a converged feasible fit");
    for (&k, &expected) in strikes.iter().zip(variances) {
        let actual = fit.slice().total_variance(k);
        assert!(
            (actual - expected).abs() <= tolerance,
            "k={k}, actual={actual}, expected={expected}, rmse={}",
            fit.rmse()
        );
    }
    assert!(fit.report().residuals().objective().is_finite());
}

#[test]
fn zeliade_table_one_curve_one_is_reproduced() {
    // Zeliade ZWP-0005 (2009), Table 1: (a,b,rho,m,sigma)=(.04,.1,-.5,0,.1).
    let strikes = [-0.3, -0.1, 0.0, 0.1, 0.3];
    let variances = [
        0.086_622_776_601_683_8,
        0.059_142_135_623_730_954,
        0.05,
        0.049_142_135_623_730_95,
        0.056_622_776_601_683_8,
    ];
    assert_curve_fit(&strikes, &variances, 2e-6);
}

#[test]
fn zeliade_table_one_curve_two_is_reproduced() {
    // Zeliade ZWP-0005 (2009), Table 1: (a,b,rho,m,sigma)=(.1,.06,-.9,.24,.06).
    let strikes = [-0.3, -0.1, 0.0, 0.1, 0.3];
    let variances = [
        0.161_759_386_497_294_7,
        0.139_075_211_801_958_48,
        0.127_803_180_252_223_6,
        0.116_698_927_727_036_69,
        0.101_851_168_824_543_15,
    ];
    assert_curve_fit(&strikes, &variances, 2e-6);
}

#[test]
fn noisy_weighted_fit_does_not_worsen_the_supplied_truth_seed() {
    let truth = RawSvi::new(0.04, 0.1, -0.5, 0.0, 0.1)
        .expect("Zeliade truth parameters define a valid Raw slice");
    let strikes = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3];
    let errors = [4e-4, -2e-4, 1e-4, 0.0, 1e-4, -2e-4, 4e-4];
    let weights = [1.0, 2.0, 5.0, 10.0, 5.0, 2.0, 1.0];
    let observations: Vec<Quote> = strikes
        .iter()
        .zip(errors)
        .zip(weights)
        .map(|((&k, error), weight)| {
            Quote::new(k, truth.total_variance(k) + error, weight)
                .expect("noisy weighted fixture remains in the quote domain")
        })
        .collect();
    let truth_objective: f64 = errors
        .iter()
        .zip(weights)
        .map(|(error, weight)| weight * error * error)
        .sum();
    assert!((truth_objective - 5.8e-7).abs() < 1e-20);
    let fit = quasi_explicit::calibrate(&observations)
        .expect("weighted noisy fixture has a converged feasible fit");
    let report = fit.report().residuals();
    assert!(report.objective() <= truth_objective * (1.0 + 1e-8));
    assert_eq!(report.positive_weight_quotes(), 7);
    assert_eq!(report.distinct_strikes(), 7);
    assert!((report.total_weight() - 26.0).abs() < f64::EPSILON);
}

#[test]
fn nearly_affine_data_never_returns_a_non_finite_success() {
    let strikes = [-0.4, -0.2, 0.0, 0.2, 0.4];
    let observations: Vec<Quote> = strikes
        .map(|k| {
            Quote::new(k, 0.04 + 1e-10 * k, 1.0).expect("nearly affine fixture is a valid quote")
        })
        .into_iter()
        .collect();
    match quasi_explicit::calibrate(&observations) {
        Ok(fit) => {
            assert!(fit.slice().validate().is_ok());
            assert!(fit.rmse().is_finite());
            assert!(fit.report().residuals().objective().is_finite());
            assert_eq!(
                fit.arbitrage_assessment().status(),
                ArbitrageStatus::NoViolationDetected
            );
        }
        Err(error) => {
            let message = error.to_string();
            assert!(
                !message.is_empty(),
                "typed calibration error must be descriptive"
            );
        }
    }
}

#[test]
fn nearly_duplicate_effective_strikes_are_rejected() {
    let observations = [0.0, 1e-15, 2e-15, 3e-15, 4e-15]
        .map(|k| Quote::new(k, 0.04, 1.0).expect("ill-conditioned fixture is still a valid quote"));
    assert!(quasi_explicit::calibrate(&observations).is_err());
}

#[test]
fn modified_power_law_hidden_small_theta_failure_is_not_certified() {
    let ssvi = Ssvi::new(
        0.0,
        Phi::modified_power_law(0.5, 0.7)
            .expect("hidden-small-theta fixture has valid phi parameters"),
    )
    .expect("hidden-small-theta fixture has valid SSVI correlation");
    assert_eq!(
        ssvi.butterfly_assessment_at(1e-2).status(),
        ArbitrageStatus::NoViolationDetected
    );
    assert_eq!(
        ssvi.butterfly_assessment_at(1e-4).status(),
        ArbitrageStatus::Indeterminate
    );
    assert_eq!(
        ssvi.global_butterfly_assessment().status(),
        ArbitrageStatus::Indeterminate
    );
}

fn index_to_f64(index: usize) -> f64 {
    f64::from(u32::try_from(index).expect("integration grid index fits in u32"))
}

#[test]
fn flat_variance_density_has_unit_mass_and_forward_moment() {
    let flat =
        RawSvi::new(0.04, 0.0, 0.0, 0.0, 1.0).expect("positive flat-variance fixture is valid");
    let lower = -8.0;
    let upper = 8.0;
    let panels = 8_000_usize;
    let width = (upper - lower) / index_to_f64(panels);
    let mut mass = 0.0;
    let mut forward = 0.0;
    for index in 0..=panels {
        let k = width.mul_add(index_to_f64(index), lower);
        let probability = risk_neutral_density(&flat, k)
            .expect("flat positive variance has a regular finite density");
        let weight = if index == 0 || index == panels {
            1.0
        } else if index % 2 == 0 {
            2.0
        } else {
            4.0
        };
        mass += weight * probability;
        forward += weight * k.exp() * probability;
    }
    mass *= width / 3.0;
    forward *= width / 3.0;
    assert!((mass - 1.0).abs() < 1e-11, "mass={mass}");
    assert!((forward - 1.0).abs() < 1e-11, "forward={forward}");
}

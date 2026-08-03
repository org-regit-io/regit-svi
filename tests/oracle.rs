// Copyright 2026 Regit.io — Nicolas Koenig
// SPDX-License-Identifier: Apache-2.0

//! Cross-checks against independently generated high-precision fixtures.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::io::{Error as IoError, ErrorKind};

use regit_svi::density::risk_neutral_density;
use regit_svi::market::conventions::log_moneyness;
use regit_svi::no_arb::butterfly::{assess_raw, g};
use regit_svi::no_arb::evidence::ArbitrageEvidence;
use regit_svi::smile::conversion::raw_to_jw;
use regit_svi::smile::raw::RawSvi;
use regit_svi::surface::ssvi::{Phi, Ssvi};

const FIXTURE: &str = include_str!("fixtures/oracle_v1.txt");

#[derive(Debug)]
struct OracleCase<'a> {
    operation: &'a str,
    name: &'a str,
    arguments: Vec<f64>,
    expected: f64,
    absolute_tolerance: f64,
    relative_tolerance: f64,
    ulps: u64,
    source: &'a str,
}

fn invalid(message: impl Into<String>) -> IoError {
    IoError::new(ErrorKind::InvalidData, message.into())
}

fn parse_case<'a>(fields: &[&'a str], line_number: usize) -> Result<OracleCase<'a>, IoError> {
    let [
        _,
        operation,
        name,
        argument_text,
        expected,
        abs,
        rel,
        ulps,
        source,
    ] = fields
    else {
        return Err(invalid(format!(
            "oracle line {line_number} does not contain nine fields"
        )));
    };
    let arguments = if argument_text.is_empty() {
        Vec::new()
    } else {
        argument_text
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()
            .map_err(|error| invalid(format!("oracle line {line_number}: {error}")))?
    };
    Ok(OracleCase {
        operation,
        name,
        arguments,
        expected: expected
            .parse()
            .map_err(|error| invalid(format!("oracle line {line_number}: {error}")))?,
        absolute_tolerance: abs
            .parse()
            .map_err(|error| invalid(format!("oracle line {line_number}: {error}")))?,
        relative_tolerance: rel
            .parse()
            .map_err(|error| invalid(format!("oracle line {line_number}: {error}")))?,
        ulps: ulps
            .parse()
            .map_err(|error| invalid(format!("oracle line {line_number}: {error}")))?,
        source,
    })
}

fn raw(arguments: &[f64]) -> Result<(RawSvi, f64), Box<dyn Error>> {
    let &[a, b, rho, m, sigma, k] = arguments else {
        return Err(Box::new(invalid("Raw oracle case requires six arguments")));
    };
    Ok((RawSvi::new(a, b, rho, m, sigma)?, k))
}

fn mm_value(operation: &str, arguments: &[f64]) -> Result<f64, Box<dyn Error>> {
    let &[a, b, rho, m, sigma] = arguments else {
        return Err(Box::new(invalid("MM oracle case requires five arguments")));
    };
    let slice = RawSvi::new(a, b, rho, m, sigma)?;
    let ArbitrageEvidence::NumericalSearch(evidence) = assess_raw(&slice, 1e-12).evidence() else {
        return Err(Box::new(invalid(
            "MM fixture did not produce search evidence",
        )));
    };
    let value = match operation {
        "mm.fukasawa.lower" => {
            evidence
                .fukasawa_interval()
                .ok_or_else(|| invalid("missing Fukasawa interval"))?
                .0
        }
        "mm.fukasawa.upper" => {
            evidence
                .fukasawa_interval()
                .ok_or_else(|| invalid("missing Fukasawa interval"))?
                .1
        }
        "mm.g2.left" => evidence.roots()[2]
            .ok_or_else(|| invalid("missing left G2 root"))?
            .lower(),
        "mm.g2.right" => evidence.roots()[3]
            .ok_or_else(|| invalid("missing right G2 root"))?
            .upper(),
        "mm.sigma_star" => evidence
            .sigma_star()
            .ok_or_else(|| invalid("missing critical sigma"))?,
        "mm.argmax_abs" => evidence
            .argmax_ell()
            .ok_or_else(|| invalid("missing objective argmax"))?
            .abs(),
        _ => return Err(Box::new(invalid("unknown MM oracle operation"))),
    };
    Ok(value)
}

#[allow(clippy::too_many_lines)]
fn evaluate(case: &OracleCase<'_>) -> Result<f64, Box<dyn Error>> {
    match case.operation {
        "raw.w" | "raw.wp" | "raw.wpp" | "raw.g" | "raw.density" => {
            let (slice, k) = raw(&case.arguments)?;
            match case.operation {
                "raw.w" => Ok(slice.total_variance(k)),
                "raw.wp" => Ok(slice.w_prime(k)),
                "raw.wpp" => Ok(slice.w_double_prime(k)),
                "raw.g" => Ok(g(&slice, k)),
                "raw.density" => Ok(risk_neutral_density(&slice, k)?),
                _ => Err(Box::new(invalid("unreachable Raw operation"))),
            }
        }
        "jw.v" | "jw.psi" | "jw.p" | "jw.c" | "jw.vtilde" => {
            let &[a, b, rho, m, sigma, maturity] = case.arguments.as_slice() else {
                return Err(Box::new(invalid("JW oracle case requires six arguments")));
            };
            let jw = raw_to_jw(&RawSvi::new(a, b, rho, m, sigma)?, maturity)?;
            match case.operation {
                "jw.v" => Ok(jw.atm_variance()),
                "jw.psi" => Ok(jw.atm_skew()),
                "jw.p" => Ok(jw.put_wing()),
                "jw.c" => Ok(jw.call_wing()),
                "jw.vtilde" => Ok(jw.min_variance()),
                _ => Err(Box::new(invalid("unreachable JW operation"))),
            }
        }
        "ssvi.power.phi" | "ssvi.power.w" => {
            let &[rho, eta, gamma, theta, k] = case.arguments.as_slice() else {
                return Err(Box::new(invalid(
                    "power-law SSVI oracle case requires five arguments",
                )));
            };
            let phi = Phi::modified_power_law(eta, gamma)?;
            if case.operation == "ssvi.power.phi" {
                Ok(phi.eval(theta))
            } else {
                Ok(Ssvi::new(rho, phi)?.total_variance(k, theta))
            }
        }
        "ssvi.heston.phi" => {
            let &[lambda, theta] = case.arguments.as_slice() else {
                return Err(Box::new(invalid(
                    "Heston phi oracle case requires two arguments",
                )));
            };
            Ok(Phi::heston(lambda)?.eval(theta))
        }
        "ssvi.heston.w" => {
            let &[rho, lambda, theta, k] = case.arguments.as_slice() else {
                return Err(Box::new(invalid(
                    "Heston SSVI oracle case requires four arguments",
                )));
            };
            Ok(Ssvi::new(rho, Phi::heston(lambda)?)?.total_variance(k, theta))
        }
        operation if operation.starts_with("mm.") => mm_value(operation, &case.arguments),
        "market.log_moneyness" => {
            let &[strike, forward] = case.arguments.as_slice() else {
                return Err(Box::new(invalid(
                    "log-moneyness oracle case requires two arguments",
                )));
            };
            Ok(log_moneyness(strike, forward))
        }
        _ => Err(Box::new(invalid(format!(
            "unknown oracle operation {}",
            case.operation
        )))),
    }
}

fn ordered_bits(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits & (1_u64 << 63) == 0 {
        bits | (1_u64 << 63)
    } else {
        !bits
    }
}

fn assert_oracle_close(case: &OracleCase<'_>, actual: f64) -> Result<(), IoError> {
    if !actual.is_finite() || !case.expected.is_finite() {
        return Err(invalid(format!(
            "{}.{} produced non-finite actual={actual}, expected={}",
            case.operation, case.name, case.expected
        )));
    }
    let difference = (actual - case.expected).abs();
    let scalar_tolerance = case
        .absolute_tolerance
        .max(case.relative_tolerance * case.expected.abs());
    let ulp_distance = ordered_bits(actual).abs_diff(ordered_bits(case.expected));
    if difference <= scalar_tolerance || ulp_distance <= case.ulps {
        Ok(())
    } else {
        Err(invalid(format!(
            "{}.{} [{}] actual={actual:.17e}, expected={:.17e}, abs={difference:.3e} > {scalar_tolerance:.3e}, ulps={ulp_distance} > {}",
            case.operation, case.name, case.source, case.expected, case.ulps
        )))
    }
}

fn validate_root_record(fields: &[&str], sources: &HashSet<&str>) -> Result<(), IoError> {
    let [_, name, lower, upper, width, residual, source] = fields else {
        return Err(invalid("oracle root record must contain seven fields"));
    };
    if !sources.contains(source) {
        return Err(invalid(format!("unknown source {source} for root {name}")));
    }
    let lower: f64 = lower
        .parse()
        .map_err(|error| invalid(format!("invalid lower root bracket: {error}")))?;
    let upper: f64 = upper
        .parse()
        .map_err(|error| invalid(format!("invalid upper root bracket: {error}")))?;
    let width: f64 = width
        .parse()
        .map_err(|error| invalid(format!("invalid root width: {error}")))?;
    let residual: f64 = residual
        .parse()
        .map_err(|error| invalid(format!("invalid root residual: {error}")))?;
    if !lower.is_finite()
        || !upper.is_finite()
        || lower > upper
        || !(0.0..=1e-59).contains(&width)
        || !(0.0..=1e-50).contains(&residual)
    {
        return Err(invalid(format!(
            "invalid bracket evidence for root {name}: [{lower}, {upper}], width={width}, residual={residual}"
        )));
    }
    Ok(())
}

#[test]
fn rust_matches_independent_decimal_oracle() -> Result<(), Box<dyn Error>> {
    let mut metadata = HashMap::new();
    let mut sources = HashSet::new();
    let mut cases = 0_usize;
    let mut roots = 0_usize;
    for (index, line) in FIXTURE.lines().enumerate() {
        let line_number = index + 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split('|').collect();
        match fields.first().copied() {
            Some("meta") => {
                let [_, key, value] = fields.as_slice() else {
                    return Err(Box::new(invalid(format!(
                        "invalid metadata on oracle line {line_number}"
                    ))));
                };
                metadata.insert(*key, *value);
            }
            Some("source") => {
                let [_, key, _] = fields.as_slice() else {
                    return Err(Box::new(invalid(format!(
                        "invalid source on oracle line {line_number}"
                    ))));
                };
                sources.insert(*key);
            }
            Some("case") => {
                let oracle_case = parse_case(&fields, line_number)?;
                if !sources.contains(oracle_case.source) {
                    return Err(Box::new(invalid(format!(
                        "unknown source {} on oracle line {line_number}",
                        oracle_case.source
                    ))));
                }
                assert_oracle_close(&oracle_case, evaluate(&oracle_case)?)?;
                cases += 1;
            }
            Some("root") => {
                validate_root_record(&fields, &sources)?;
                roots += 1;
            }
            _ => {
                return Err(Box::new(invalid(format!(
                    "unknown record on oracle line {line_number}"
                ))));
            }
        }
    }
    if metadata.get("format") != Some(&"regit-svi-mpmath-oracle-v2")
        || metadata.get("generator_version") != Some(&"2.0.0")
        || metadata.get("mpmath_version") != Some(&"1.4.1")
        || metadata.get("decimal_digits") != Some(&"100")
        || metadata.get("rounding") != Some(&"mpmath-libmp-round-nearest")
        || metadata.get("root_target_width") != Some(&"1e-60")
        || cases < 25
        || roots != 4
    {
        return Err(Box::new(invalid(
            "oracle metadata or case coverage is incomplete",
        )));
    }
    Ok(())
}

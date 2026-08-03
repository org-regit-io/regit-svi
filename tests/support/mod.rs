// Copyright 2026 Regit.io — Nicolas Koenig
// SPDX-License-Identifier: Apache-2.0

//! Deterministic integration-test support.

macro_rules! assert_close {
    ($left:expr, $right:expr, epsilon = $epsilon:expr) => {{
        let left = $left;
        let right = $right;
        let epsilon = $epsilon;
        ::approx::assert_abs_diff_eq!(left, right, epsilon = epsilon);
    }};
}

pub(crate) use assert_close;

/// Small `SplitMix64` generator with an explicit recorded seed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    pub(crate) fn unit_f64(&mut self) -> f64 {
        let high = u32::try_from(self.next_u64() >> 32).unwrap_or(u32::MAX);
        f64::from(high) / (f64::from(u32::MAX) + 1.0)
    }

    pub(crate) fn range(&mut self, lower: f64, upper: f64) -> f64 {
        (upper - lower).mul_add(self.unit_f64(), lower)
    }
}

// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! How an encoder fits its settings to the [`quality`](crate::quality)
//! scale.
//!
//! The setting of each of [`CALIBRATION_LEVELS`] is the one whose mean
//! grade on the tuning set is nearest the level's target, and
//! [`interpolate`] gives those between them. An encoder may calibrate
//! other configurations, such as one channel, to the same targets on the
//! tuning set converted to them. Where PEAQ grades a configuration apart,
//! as it grades lower sampling frequencies far lower at any bitrate, an
//! encoder may take over the settings of one it could calibrate.

use crate::quality::MAX_LEVEL;

/// The levels an encoder calibrates a configuration at, from 0 to
/// [`MAX_LEVEL`] in steps of 10.
pub const CALIBRATION_LEVELS: [u8; 11] = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];

/// An encoder's setting for `level`, given its setting at each of
/// [`CALIBRATION_LEVELS`]: linear between the two levels around it.
///
/// # Panics
///
/// If `level` is above [`MAX_LEVEL`].
pub fn interpolate(level: u8, settings: &[f64; CALIBRATION_LEVELS.len()]) -> f64 {
    assert!(level <= MAX_LEVEL, "a level of 0 to {MAX_LEVEL}: {level}");
    let below = CALIBRATION_LEVELS
        .iter()
        .rposition(|&calibrated| calibrated <= level)
        .expect("the lowest calibration level is 0");
    let Some(&above_level) = CALIBRATION_LEVELS.get(below + 1) else {
        return settings[below];
    };
    let below_level = CALIBRATION_LEVELS[below];
    let t = f64::from(level - below_level) / f64::from(above_level - below_level);
    settings[below] + t * (settings[below + 1] - settings[below])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_interpolated_between_calibration_levels() {
        let settings = CALIBRATION_LEVELS.map(|level| 2.0 * f64::from(level) - 1.0);
        for level in 0..=MAX_LEVEL {
            let setting = interpolate(level, &settings);
            assert!(
                (setting - (2.0 * f64::from(level) - 1.0)).abs() < 1e-12,
                "{level}"
            );
        }
        let mut settings = [0.0; CALIBRATION_LEVELS.len()];
        settings[3] = 10.0;
        assert_eq!(interpolate(25, &settings), 5.0);
        assert_eq!(interpolate(30, &settings), 10.0);
        assert!((interpolate(37, &settings) - 3.0).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "a level of 0 to 100")]
    fn a_level_above_the_scale_panics() {
        interpolate(101, &[0.0; CALIBRATION_LEVELS.len()]);
    }
}

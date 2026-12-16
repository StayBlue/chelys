// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The noise offset of each level of the [`quality`] scale, in one channel
//! and in more.
//!
//! Spec gap: neither standard has a scale of quality, nor says how much
//! noise a variable rate should allow. The offsets are calibrated with
//! PEAQ (GstPEAQ 0.6.1, black box) as [`quality`] defines the scale: those
//! of [`CALIBRATION_LEVELS`] are the offsets whose mean grade over its 51
//! tracks of nine kinds of music meets each level's target, interpolated
//! between offsets of -9 to 12 dB swept in steps of 1.5 to 3 dB, and
//! rounded to 0.1 dB. They were calibrated again once the steps of all
//! bands were chosen together (see
//! [`choose_steps`](crate::loops::steps::choose_steps)) and more frames with
//! attacks were coded in short blocks, which raised the grades at each
//! offset: before, the levels below 100 were 0.9 to 3.3 dB lower in
//! stereo, and 1.3 to 4.2 dB in one channel. Level 100 and the sampling
//! frequencies below 32 kHz keep the offsets from before.

use chelys_core::__private::calibration::{self, CALIBRATION_LEVELS};

/// Offsets in dB, for each of [`CALIBRATION_LEVELS`].
type Offsets = [f64; CALIBRATION_LEVELS.len()];

/// Two channels, calibrated at 44.1 kHz: from 59 kbit/s on average at
/// level 0 to 115 at 50, 161 at 80, 177 at 90 and 226 at 100, where the
/// mean grades were -3.029, -0.720, -0.120, -0.030 and 0.092.
///
/// Level 100 is not at its grade of 0, which -4 dB, about 184 kbit/s,
/// would meet: it keeps the offset it had before, so that the scale ends
/// no lower than it did.
///
/// Swept, the mean grade was 0.100 at -9 dB, 0.087 at -7.5, 0.066 at -6,
/// 0.024 at -4.5, -0.045 at -3, -0.142 at -1.5, -0.281 at 0, -0.550 at
/// 1.5, -0.959 at 3, -1.539 at 4.5, -2.320 at 6, -2.823 at 7.5, -3.176 at 9
/// and -3.501 at 12.
const STEREO: Offsets = [8.3, 6.3, 5.2, 4.3, 3.3, 2.2, 1.1, -0.1, -1.8, -3.3, -7.9];

/// One channel, calibrated at 44.1 kHz on the tracks mixed down to the
/// mean of their channels: from 34 kbit/s on average at level 0 to 63 at
/// 50, 84 at 80, 91 at 90 and 120 at 100, where the mean grades were
/// -3.007, -0.741, -0.119, -0.030 and 0.090. Level 100 keeps the offset it
/// had before, as in [`STEREO`]; -2 dB, about 95 kbit/s, would meet its
/// grade of 0.
///
/// Swept, the mean grade was 0.078 at -9 dB, 0.090 at -7.5, 0.084 at -6,
/// 0.073 at -4.5, 0.037 at -3, -0.020 at -1.5, -0.119 at 0, -0.337 at
/// 1.5, -0.684 at 3, -1.210 at 4.5, -2.014 at 6, -2.557 at 7.5, -3.007 at 9
/// and -3.444 at 12.
const MONO: Offsets = [9.0, 7.1, 5.8, 5.0, 4.1, 3.2, 2.1, 1.0, 0.0, -1.3, -6.7];

/// Two channels at the sampling frequencies below 32 kHz: those of
/// [`STEREO`] before they were calibrated again (see [`noise_offset_db`]).
const LOWER_STEREO: Offsets = [7.4, 5.3, 4.1, 2.9, 1.8, 0.7, -0.6, -2.3, -4.3, -6.6, -7.9];

/// One channel at the sampling frequencies below 32 kHz: those of [`MONO`]
/// before they were calibrated again.
const LOWER_MONO: Offsets = [7.7, 5.5, 4.4, 3.2, 2.2, 1.2, 0.1, -1.4, -3.3, -5.5, -6.7];

/// The noise offset, in dB, of `level` (see
/// [`Rate::Variable`](crate::Rate::Variable)) in `channels` channels at
/// `sample_rate`: one channel's table in one, and two channels' in more.
///
/// Spec gap: the sampling frequencies from 32 kHz up take the offsets
/// calibrated at 44.1 kHz (at level 80 in stereo, the tracks graded -0.166
/// at 48 kHz), and the configurations of three channels and more those of
/// two. An offset is a measure against the psychoacoustic model's
/// allowance, whatever the sampling frequency and the channels: each
/// channel is coded within its own allowance, a pair's channels as those
/// of two, and the grade falls steadily as the offset rises.
///
/// The sampling frequencies below 32 kHz keep the offsets the levels had
/// before they were calibrated again. PEAQ grades streams at 22.05 kHz and
/// below far lower at any bitrate, and cannot judge those at 11.025 kHz
/// and below: at level 80 in stereo at 22.05 kHz, the tracks graded -0.816
/// with these offsets, far below the level's target already, and -1.344
/// with those of 44.1 kHz.
///
/// # Panics
///
/// If `level` is above [`MAX_LEVEL`](chelys_core::quality::MAX_LEVEL).
pub(crate) fn noise_offset_db(level: u8, channels: usize, sample_rate: u32) -> f64 {
    let offsets = match (sample_rate, channels) {
        (..32_000, 1) => &LOWER_MONO,
        (..32_000, _) => &LOWER_STEREO,
        (_, 1) => &MONO,
        _ => &STEREO,
    };
    calibration::interpolate(level, offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rate::Control;
    use crate::{Config, ConfigError, Rate};

    const TABLES: [&Offsets; 4] = [&STEREO, &MONO, &LOWER_STEREO, &LOWER_MONO];

    /// A higher level never allows more noise.
    #[test]
    fn the_offset_falls_as_the_level_rises() {
        for (table, offsets) in TABLES.iter().enumerate() {
            for pair in offsets.windows(2) {
                assert!(pair[1] < pair[0], "table {table}: {offsets:?}");
            }
        }
    }

    /// A level is the variable rate of its offset, for the configuration's
    /// own table and sampling frequency.
    #[test]
    fn a_level_lowers_to_the_variable_rate_of_its_offset() {
        let cases = [
            (44_100, 2, &STEREO),
            (44_100, 1, &MONO),
            (48_000, 1, &MONO),
            (32_000, 2, &STEREO),
            (24_000, 1, &LOWER_MONO),
            (22_050, 2, &LOWER_STEREO),
            (8_000, 1, &LOWER_MONO),
            (48_000, 6, &STEREO),
            (96_000, 8, &STEREO),
        ];
        for (sample_rate, channels, offsets) in cases {
            for (index, level) in CALIBRATION_LEVELS.into_iter().chain([55]).enumerate() {
                let noise_offset_db = offsets
                    .get(index)
                    .copied()
                    .unwrap_or_else(|| (offsets[5] + offsets[6]) / 2.0);
                let lower = |rate| {
                    Config::new(sample_rate, channels, rate)
                        .lower()
                        .unwrap()
                        .stream
                };
                let mut quality = lower(Rate::Quality { level });
                let variable = lower(Rate::Variable { noise_offset_db });
                let context = format!("{sample_rate} Hz, {channels} channels, level {level}");
                let Control::Variable {
                    noise_offset_db: offset,
                } = quality.control
                else {
                    panic!("{context}: {quality:?}");
                };
                assert!((offset - noise_offset_db).abs() < 1e-12, "{context}");
                quality.control = variable.control;
                assert_eq!(quality, variable, "{context}");
            }
        }
    }

    #[test]
    fn a_level_above_the_scale_is_refused() {
        let config = Config::new(44_100, 2, Rate::Quality { level: 101 });
        assert_eq!(
            config.check(),
            Err(ConfigError::QualityLevel { level: 101 })
        );
    }
}

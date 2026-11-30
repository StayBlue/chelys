// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The setting of each level of the [`quality`] scale, in one channel and
//! in two: a budget in bits per line per channel, and at the sampling
//! frequencies of MPEG-2.5 a noise offset.
//!
//! Spec gap: neither standard has a scale of quality, nor says how many
//! bits a variable bitrate should spend, or how much noise it should allow.
//! The settings are calibrated with PEAQ (GstPEAQ 0.6.1, black box) as
//! [`quality`] defines the scale: those of [`CALIBRATION_LEVELS`] are the
//! settings whose mean grade over its 51 tracks of nine kinds of music
//! meets each level's target, interpolated between the settings swept.

use chelys_core::quality::{self, CALIBRATION_LEVELS};

/// Bits per line per channel, for each of [`CALIBRATION_LEVELS`].
type Budgets = [f64; CALIBRATION_LEVELS.len()];

/// Two channels, calibrated at 44.1 kHz in joint stereo: from 79 kbit/s
/// on average at level 0 to 127 at 50, 192 at 80 and 253 at 100.
///
/// Swept, budgets of 56, 64, 72, 80, 96, 112, 128, 144, 160, 176, 192,
/// 224, 256, 288 and 320 kbit/s averaged 56, 64, 72, 80, 96, 112, 128,
/// 143, 158, 173, 188, 214, 231, 238 and 253 kbit/s, and mean grades of
/// -3.604, -3.523, -3.334, -2.974, -1.949, -1.172, -0.748, -0.496,
/// -0.341, -0.226, -0.133, -0.042, -0.017, -0.011 and -0.008. No budget
/// reaches level 100's grade of 0: the more a budget holds, the more of
/// its frames meet their allowance and leave bits unspent. Level 100 is
/// the highest bitrate, whose grade is nearest 0.
///
/// The variable bitrate by the noise ([`VariableTarget::Noise`]) that the
/// levels were calibrated on before spent more bits on most levels, its
/// noise held at the model's allowance in each frame: 143 kbit/s at level
/// 50, 211 at 80 and 260 at 100; but fewer at the lowest, 72 kbit/s at
/// level 0. At its 215 kbit/s at level 80, level 87, of the same total
/// size, graded 0.072 higher (48 of 51 tracks higher), PEAQ's measure of
/// level difference (ADBB) falling from 0.30 to -0.06.
///
/// [`VariableTarget::Noise`]: crate::rate::VariableTarget::Noise
const STEREO: Budgets = [
    0.90, 1.00, 1.10, 1.20, 1.31, 1.45, 1.65, 1.93, 2.23, 2.71, 3.63,
];

/// One channel, calibrated at 44.1 kHz on the tracks mixed down to the
/// mean of their channels: from 45 kbit/s on average at level 0 to 70 at
/// 50, 95 at 80 and 109 at 100.
///
/// Swept, budgets of 32, 40, 48, 56, 64, 72, 80, 96, 112, 128 and 144
/// kbit/s averaged 32, 40, 48, 56, 64, 72, 80, 96, 111, 126 and 139 kbit/s,
/// and mean grades of -3.566, -3.403, -2.776, -1.774, -1.072, -0.661,
/// -0.418, -0.115, 0.020, 0.086 and 0.114. The variable bitrate by the
/// noise spent 42 kbit/s at level 0, 85 at 50, 112 at 80 and 128 at 100;
/// at its 114 kbit/s at level 80, a budget of 115 kbit/s, of the same
/// total size, graded 0.132 higher, every track higher.
const MONO: Budgets = [
    1.02, 1.15, 1.24, 1.35, 1.45, 1.59, 1.77, 1.99, 2.17, 2.41, 2.49,
];

/// The budget, in bits per line per channel, of `level` (see
/// [`VariableTarget::Budget`](crate::rate::VariableTarget::Budget)) in
/// `channels` channels.
///
/// Spec gap: the other sampling frequencies of ISO/IEC 11172-3 and the
/// lower ones of ISO/IEC 13818-3 take the budgets calibrated at 44.1 kHz,
/// in bits per line, as PEAQ grades every stream at 22.05 kHz far below the
/// same stream's grade at 44.1 kHz would be (see [`noise_offset_db`]).
/// There, at 104 kbit/s in two channels, level 83, of the same total size
/// as the variable bitrate by the noise at level 80, graded 0.144 higher
/// (38 of 51 tracks higher); but the tracks it had given the most bits fell
/// furthest, by up to 0.68, as a budget gives every track alike.
///
/// # Panics
///
/// If `level` is above [`quality::MAX_LEVEL`].
pub(crate) fn bits_per_line(level: u8, channels: usize) -> f64 {
    let budgets = match channels {
        1 => &MONO,
        _ => &STEREO,
    };
    quality::interpolate(level, budgets)
}

/// Noise offsets in dB, for each of [`CALIBRATION_LEVELS`].
type Offsets = [f64; CALIBRATION_LEVELS.len()];

/// Two channels, calibrated at 44.1 kHz in joint stereo, as the scale's
/// variable bitrate was before its budgets: from 72 kbit/s on average at
/// level 0 to 143 at 50, 211 at 80 and 260 at 100. The offsets were swept
/// from -6 to 12 dB in steps of 1.5 to 3 dB, and rounded to 0.1 dB.
///
/// No offset reaches level 0's grade of -3: the mean grade falls to -2.98
/// at 12 dB, and below that PEAQ stops judging (see [`quality`]), so level
/// 0 is 12 dB. Swept, the mean grade was 0.041 at -6 dB, 0.026 at -3,
/// -0.024 at 0, -0.081 at 1.5, -0.160 at 3, -0.286 at 4.5, -0.467 at 6,
/// -0.894 at 7.5, -1.678 at 9, -2.752 at 10.5 and -2.978 at 12.
const STEREO_OFFSETS: Offsets = [12.0, 10.0, 9.3, 8.6, 7.8, 7.0, 6.0, 4.3, 2.2, 0.1, -1.5];

/// One channel, calibrated as [`STEREO_OFFSETS`] on the tracks mixed down
/// to the mean of their channels: from 42 kbit/s on average at level 0 to
/// 85 at 50, 112 at 80 and 128 at 100.
///
/// As in two channels, no offset reaches -3; the mean grade falls to
/// -2.91 at 9 dB, which is level 0. Swept, the mean grade was 0.089 at
/// -3 dB, -0.016 at 0, -0.113 at 1.5, -0.260 at 3, -0.524 at 4.5, -1.291
/// at 6, -2.793 at 7.5, -2.912 at 9 and -2.384 at 12.
const MONO_OFFSETS: Offsets = [9.0, 7.1, 6.6, 6.2, 5.6, 4.9, 4.3, 3.1, 1.6, 0.2, -0.5];

/// The noise offset, in dB, of `level` (see
/// [`VariableTarget::Noise`](crate::rate::VariableTarget::Noise)) in
/// `channels` channels, at the sampling frequencies of MPEG-2.5.
///
/// Spec gap: MPEG-2.5 takes the offsets calibrated at 44.1 kHz, as PEAQ
/// cannot grade it at all. It keeps the variable bitrate by the noise,
/// rather than a budget: at 8 kHz, at the budgets of levels 0 and 30, a
/// panned fade of noise decoded, in its windows near -63 dB, 1.9 dB too
/// loud in its quieter channel, and quiet bursts of a tone 0.3 dB too
/// quiet, beyond the bounds of the tests
/// `a_panned_fade_keeps_its_image_as_at_the_lower_sampling_frequencies` and
/// `quiet_and_sparse_signals_keep_their_level_as_at_the_lower_sampling_frequencies`,
/// which the offsets meet. An offset is a measure against the
/// psychoacoustic model's allowance, whatever the sampling frequency. At
/// 22.05 kHz, over the tracks converted to it in two channels, the mean
/// grade was -1.031 at -3 dB (142 kbit/s), -1.491 at 0, -2.145 at 3,
/// -2.846 at 6, -3.439 at 9 and -3.770 at 12 (32 kbit/s).
///
/// # Panics
///
/// If `level` is above [`quality::MAX_LEVEL`].
pub(crate) fn noise_offset_db(level: u8, channels: usize) -> f64 {
    let offsets = match channels {
        1 => &MONO_OFFSETS,
        _ => &STEREO_OFFSETS,
    };
    quality::interpolate(level, offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rate::{StreamRate, VariableTarget};
    use crate::{ChannelMode, Config, Rate};

    /// A higher level never spends fewer bits, nor allows more noise.
    #[test]
    fn the_setting_follows_the_level() {
        for (table, budgets) in [&STEREO, &MONO].iter().enumerate() {
            for pair in budgets.windows(2) {
                assert!(pair[1] > pair[0], "budgets {table}: {budgets:?}");
            }
        }
        for (table, offsets) in [&STEREO_OFFSETS, &MONO_OFFSETS].iter().enumerate() {
            for pair in offsets.windows(2) {
                assert!(pair[1] < pair[0], "offsets {table}: {offsets:?}");
            }
        }
    }

    /// A level is a budget of its bits per line in the configuration's own
    /// table, times the lines of every channel, within the bounds; at the
    /// sampling frequencies of MPEG-2.5, the variable rate of its offset.
    #[test]
    fn a_level_lowers_to_its_budget_or_offset() {
        let cases = [
            (44_100, ChannelMode::Stereo, &STEREO, &STEREO_OFFSETS, 2),
            (
                32_000,
                ChannelMode::DualChannel,
                &STEREO,
                &STEREO_OFFSETS,
                2,
            ),
            (48_000, ChannelMode::Mono, &MONO, &MONO_OFFSETS, 1),
            (22_050, ChannelMode::Stereo, &STEREO, &STEREO_OFFSETS, 2),
            (16_000, ChannelMode::Mono, &MONO, &MONO_OFFSETS, 1),
            (11_025, ChannelMode::Stereo, &STEREO, &STEREO_OFFSETS, 2),
            (8_000, ChannelMode::Mono, &MONO, &MONO_OFFSETS, 1),
        ];
        for (sample_rate, mode, budgets, offsets, channels) in cases {
            for (index, level) in CALIBRATION_LEVELS.into_iter().chain([55]).enumerate() {
                let quality = Rate::Quality {
                    level,
                    min_kbps: Some(32),
                    max_kbps: Some(64),
                };
                let setting = |table: &[f64; 11]| {
                    (table.get(index).copied()).unwrap_or_else(|| (table[5] + table[6]) / 2.0)
                };
                let expected = match sample_rate {
                    8_000 | 11_025 | 12_000 => VariableTarget::Noise {
                        noise_offset_db: setting(offsets),
                    },
                    _ => VariableTarget::Budget {
                        bits_per_second: (setting(budgets)
                            * f64::from(sample_rate)
                            * f64::from(channels))
                        .round()
                        .clamp(32_000.0, 64_000.0) as u32,
                    },
                };
                let config = Config::new(sample_rate, mode, quality).lower().unwrap();
                let StreamRate::Variable(rate) = config.rate else {
                    panic!("{config:?}");
                };
                let context = format!("{sample_rate} Hz {mode:?}, level {level}");
                match (rate.target, expected) {
                    (
                        VariableTarget::Noise { noise_offset_db },
                        VariableTarget::Noise {
                            noise_offset_db: expected,
                        },
                    ) => assert!((noise_offset_db - expected).abs() < 1e-12, "{context}"),
                    (target, expected) => assert_eq!(target, expected, "{context}"),
                }
                assert_eq!(
                    (
                        rate.lowest.bits_per_second(),
                        rate.highest.bits_per_second()
                    ),
                    (32_000, 64_000),
                    "{context}"
                );
            }
        }
    }
}

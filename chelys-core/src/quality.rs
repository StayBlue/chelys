// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The scale of quality that chelys's encoders share at a variable
//! bitrate: a level from 0 to [`MAX_LEVEL`], higher for better quality.
//!
//! A level stands for a grade, [`target_odg`]: an Objective Difference
//! Grade (ODG) of PEAQ, the basic version of ITU-R BS.1387, from -3
//! ("annoying") at 0 to 0 ("imperceptible") at 100, closer together in
//! grade toward the top:
//!
//! `target_odg(level) = -3 (1 - level / 100)²`
//!
//! Each encoder maps a level onto a setting of its own, such as the noise
//! its bands are allowed beyond what its psychoacoustic model allows,
//! chosen so that music coded at 44.1 kHz in stereo grades about the
//! level's target on average.
//!
//! What is promised: within a configuration, a higher level gives a
//! stream of no lower quality, and mostly a larger one. Across encoders, a
//! level gives about the same quality on music at 44.1 kHz in stereo, and
//! only roughly so in other configurations, as each encoder says of its
//! `Rate::Quality`. A level does not give a bitrate, which follows the
//! music.

// The grades are the mean ODG, as GstPEAQ 0.6.1 computes it, with both
// signals given to it at 48 kHz as 16-bit PCM, over the whole of each of
// 51 tracks of nine kinds of music, the tuning set of chelys's corpus, at
// 44.1 kHz in stereo; see `calibration` for how an encoder's settings are
// fitted to them.
//
// The floor of -3: PEAQ's grade stops following the coding below about
// -3. On 18 of the tuning set's tracks, chelys's MP3 encoder at 44.1 kHz
// in stereo graded -2.96 at an average of 73 kbit/s, but -2.06 at 45
// kbit/s and -1.36 at 32 kbit/s, the grade rising again as the coding
// grew worse. An encoder that cannot reach -3 maps level 0 onto the
// setting of its lowest mean grade.
//
// The square: ODG flattens as it nears 0, so that equal steps of it take
// ever more bits. Linear in the grade, the levels from 75 to 100 would
// hold all of -1 to 0, where most streams are coded; squared, the levels
// from 50 to 100 do. Chelys's MP3 encoder at 44.1 kHz in stereo averaged
// 79 kbit/s at level 0, 127 at 50, 192 at 80 and 253 at 100.

/// The highest level, of the best quality.
pub const MAX_LEVEL: u8 = 100;

/// The mean Objective Difference Grade that `level` stands for.
///
/// # Panics
///
/// If `level` is above [`MAX_LEVEL`].
pub fn target_odg(level: u8) -> f64 {
    assert!(level <= MAX_LEVEL, "a level of 0 to {MAX_LEVEL}: {level}");
    let below = 1.0 - f64::from(level) / f64::from(MAX_LEVEL);
    -3.0 * below * below
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_targets_run_from_annoying_to_imperceptible() {
        assert_eq!(target_odg(0), -3.0);
        assert_eq!(target_odg(50), -0.75);
        assert_eq!(target_odg(MAX_LEVEL), 0.0);
        for level in 0..MAX_LEVEL {
            assert!(target_odg(level) < target_odg(level + 1), "{level}");
        }
    }
}

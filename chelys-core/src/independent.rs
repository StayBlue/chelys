// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! Which frames of a stream a decoder can start at without the bytes before
//! them, where a caller asks for them about every so many samples, as where
//! a stream is cut into segments of a duration.

use std::num::NonZeroU32;

/// Whether frame `index`, of frames of `frame_samples` samples counted from
/// the stream's start, is one to start independently: the first, and, with
/// a `period` in samples, the frame whose start is nearest each multiple of
/// the period, the later where two are as near: frame `j` if some `n` has
/// `(j - 1/2) f <= n p < (j + 1/2) f`, for frames of `f` samples and a
/// period of `p`. A period shorter than a frame makes every frame one.
pub fn starts_independent(index: u64, frame_samples: u32, period: Option<NonZeroU32>) -> bool {
    let Some(period) = period else {
        return index == 0;
    };
    if index == 0 {
        return true;
    }
    let (f, p, j) = (
        u128::from(frame_samples),
        u128::from(period.get()),
        u128::from(index),
    );
    // The least multiple at or after the frame's start less half a frame.
    let n = ((2 * j - 1) * f).div_ceil(2 * p);
    2 * n * p < (2 * j + 1) * f
}

#[cfg(test)]
mod tests {
    use super::*;

    fn independent(frame_samples: u32, period: u32, frames: u64) -> Vec<u64> {
        let period = NonZeroU32::new(period);
        (0..frames)
            .filter(|&j| starts_independent(j, frame_samples, period))
            .collect()
    }

    /// Without a period, the first frame only.
    #[test]
    fn without_a_period_the_first_frame_only() {
        assert!(starts_independent(0, 1152, None));
        assert!((1..10_000).all(|j| !starts_independent(j, 1152, None)));
        assert!(!starts_independent(u64::MAX, 2048, None));
    }

    /// The first frame is always one, whatever the period.
    #[test]
    fn the_first_frame_is_always_independent() {
        for period in [1, 1000, 2048, 264_600, u32::MAX] {
            assert!(starts_independent(0, 2048, NonZeroU32::new(period)));
        }
    }

    /// A period of whole frames chooses every so many frames.
    #[test]
    fn exact_multiples() {
        assert_eq!(independent(1152, 3 * 1152, 10), [0, 3, 6, 9]);
        assert_eq!(independent(2048, 10 * 2048, 41), [0, 10, 20, 30, 40]);
        assert_eq!(independent(1024, 1024, 5), [0, 1, 2, 3, 4]);
    }

    /// Six seconds at 44.1 kHz in frames of 2048 samples, 129.199...
    /// frames: mostly 129 frames apart, 130 now and then, each chosen frame
    /// within half a frame of its multiple of the period.
    #[test]
    fn a_period_of_no_whole_frames() {
        let chosen = independent(2048, 264_600, 20_000);
        assert_eq!(chosen[..4], [0, 129, 258, 388]);
        let gaps: Vec<u64> = chosen.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.iter().all(|&g| g == 129 || g == 130));
        for (n, &j) in chosen.iter().enumerate() {
            let multiple = n as f64 * 264_600.0 / 2048.0;
            assert!((j as f64 - multiple).abs() <= 0.5, "frame {j}");
        }
        // One chosen frame for each multiple within the frames.
        assert_eq!(chosen.len(), (19_999 * 2048 + 1024) / 264_600 + 1);
    }

    /// A multiple half way between two frames' starts chooses the later.
    #[test]
    fn ties_go_to_the_later_frame() {
        // Multiples at 1.5, 3, 4.5 and 6 frames.
        assert_eq!(independent(1152, 1152 + 576, 7), [0, 2, 3, 5, 6]);
        assert_eq!(independent(2048, 2048 + 1024, 7), [0, 2, 3, 5, 6]);
    }

    /// A period shorter than a frame chooses every frame.
    #[test]
    fn periods_shorter_than_a_frame() {
        for period in [1, 500, 1023, 2047] {
            assert_eq!(
                independent(2048, period, 1000),
                (0..1000).collect::<Vec<_>>()
            );
        }
    }

    /// Far into a long stream, the arithmetic stays exact.
    #[test]
    fn far_into_a_stream() {
        let period = NonZeroU32::new(u32::MAX);
        // Frame j of 1024 samples starts at the 2048th multiple of the
        // period, and its neighbours half a frame from no multiple.
        let j = 2 * u64::from(u32::MAX);
        assert!(starts_independent(j, 1024, period));
        assert!(!starts_independent(j - 1, 1024, period));
        assert!(!starts_independent(j + 1, 1024, period));
        assert!(starts_independent(u64::MAX / 2, 1, NonZeroU32::new(1)));
    }
}

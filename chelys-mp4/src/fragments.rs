// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! What every fragmented file is to write beyond its stream, and the error
//! of a stream that does not keep to the length it declared.

use std::fmt;
use std::num::NonZeroU32;

/// What a fragmented encoder or writer is to write, beyond the stream.
/// Durations are in samples of each channel at the rate a decoder outputs:
/// the sample rate, for AAC, FLAC and ALAC, and 48 kHz for Opus.
///
/// By default, the input's length is not declared, and each fragment lasts
/// about a second. [`fragment_samples`](Self::fragment_samples) gives the
/// fragments another duration, and [`manual`](Self::manual) leaves where
/// they end to the caller; whichever of the two is called last holds.
/// Either way, the encoder's or writer's `end_fragment` ends a fragment
/// when called, its `finish` ends the last, and a fragment ends once it
/// has 2^24 frames (16 777 216), the most that one holds: about 99 hours of
/// AAC-LC at 48 kHz, or 23 minutes of FLAC blocks of 16 samples at 192 kHz.
/// `finish` keeps the stream's last frames, those that end with the input,
/// in its last fragment: where they would take the fragment before them
/// past 2^24 frames, it ends that fragment first, with fewer.
///
/// A fragment's frames are held in memory until it ends, with 8 bytes for
/// each frame besides its own; while the fragment is written, they take
/// about twice that. The memory taken is kept for the fragments after it,
/// so that it is that of the largest fragment so far. A stream whose
/// fragments the caller does not end is held whole, up to 2^24 frames, of
/// which the 8 bytes each alone come to 128 MiB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FragmentOptions {
    length: Option<u64>,
    boundaries: Boundaries,
}

/// Where fragments end, besides where the caller ends them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Boundaries {
    /// At each second.
    #[default]
    OneSecond,
    /// At each multiple of the samples given.
    Every(NonZeroU32),
    /// Nowhere.
    Manual,
}

impl FragmentOptions {
    /// Declares the samples of each channel that the input will have, so
    /// that the file presents them exactly, as a file written whole does:
    /// the encoder or writer takes no more, and its `finish` fails with
    /// fewer. They are counted: of chelys's AAC encoder, as
    /// `chelys_aac::Finished::samples` counts them; of Opus packets, after
    /// the pre-skip, and of AAC packets of a known delay, after it, the
    /// samples before the padding; and of FLAC and ALAC packets, and AAC
    /// packets whose delay is not known, every sample they decode to.
    pub fn length(mut self, samples: u64) -> Self {
        self.length = Some(samples);
        self
    }

    /// Has each fragment last about `samples` samples of each channel: as
    /// many whole frames as end nearest each multiple of `samples`, counted
    /// from the stream's start, and a frame at least. A duration in samples
    /// is exact at every sample rate, as the file's times are in samples.
    /// A fragment that `end_fragment` ends early does not move the
    /// multiples: the next ends at the next of them.
    ///
    /// Fragments of no fixed duration, or longer than `u32::MAX` samples,
    /// are [`manual`](Self::manual).
    pub fn fragment_samples(mut self, samples: NonZeroU32) -> Self {
        self.boundaries = Boundaries::Every(samples);
        self
    }

    /// Has fragments end only where the caller ends them: at each call of
    /// the encoder's or writer's `end_fragment`, and at its `finish`, which
    /// writes every frame not yet written, in one last fragment or, where
    /// the stream's last frames would take it past 2^24 frames, in two; and
    /// once a fragment has 2^24 frames.
    ///
    /// `end_fragment` ends the fragment at the frames written, not at the
    /// latest input: a [`FragmentedWriter`](crate::FragmentedWriter) holds
    /// the latest packet, or two, of a stream that ends with padding, and
    /// chelys's AAC encoder codes a frame only once it has the input it
    /// looks ahead to. A caller that ends fragments where its own segments
    /// end counts the frames and samples each fragment holds, from its
    /// [`FragmentInfo`](crate::FragmentInfo).
    ///
    /// Any `SegmentIndexBox` that the caller writes of the fragments limits
    /// each subsegment it indexes to a duration of 2^32 - 1 in its timescale
    /// and to 2^31 - 1 bytes.
    pub fn manual(mut self) -> Self {
        self.boundaries = Boundaries::Manual;
        self
    }

    /// The samples of each channel declared, if any.
    pub(crate) fn declared_length(&self) -> Option<u64> {
        self.length
    }

    /// The duration of each fragment, in a track of `timescale`, or `None`
    /// where they are manual.
    pub(crate) fn fragment_samples_at(&self, timescale: u32) -> Option<NonZeroU32> {
        match self.boundaries {
            Boundaries::OneSecond => Some(NonZeroU32::new(timescale).expect("a timescale")),
            Boundaries::Every(samples) => Some(samples),
            Boundaries::Manual => None,
        }
    }
}

/// An input whose length is not the one declared, which the init segment
/// of a fragmented file gives, or which a file of packets is to present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LengthError {
    /// The samples of each channel declared.
    pub length: u64,
    /// The samples of each channel the input would have had: of a stream
    /// of packets, those its packets decode to after any delay, the
    /// padding included.
    pub samples: u64,
}

impl fmt::Display for LengthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "an input of {} samples of each channel, where {} were declared",
            self.samples, self.length
        )
    }
}

impl std::error::Error for LengthError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_later_of_fragment_samples_and_manual_holds() {
        let samples = NonZeroU32::new(4096).unwrap();
        let every = FragmentOptions::default().fragment_samples(samples);
        let manual = FragmentOptions::default().manual();
        assert_eq!(
            FragmentOptions::default().fragment_samples_at(44_100),
            NonZeroU32::new(44_100)
        );
        assert_eq!(every.fragment_samples_at(44_100), Some(samples));
        assert_eq!(manual.fragment_samples_at(44_100), None);
        assert_eq!(every.manual(), manual);
        assert_eq!(manual.fragment_samples(samples), every);
        let other = NonZeroU32::new(1).unwrap();
        assert_eq!(
            every.fragment_samples(other).fragment_samples_at(8),
            Some(other)
        );
        // The length is kept, whichever comes first.
        let long = manual.length(1 << 40).fragment_samples(samples).manual();
        assert_eq!(long.declared_length(), Some(1 << 40));
        assert_eq!(long, FragmentOptions::default().manual().length(1 << 40));
        assert_eq!(FragmentOptions::default().declared_length(), None);
    }
}

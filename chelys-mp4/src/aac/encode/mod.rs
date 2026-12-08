// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! chelys's own AAC encoder into an MP4 file: PCM coded by
//! [`chelys_aac::Encoder`] as raw frames, which the file holds as they are
//! coded, its track described as it is of any AAC stream (see
//! [`aac`](super)). An [`Encoder`] writes the file whole, a
//! [`StreamingEncoder`] as the frames come, its sample tables last, and a
//! [`FragmentedEncoder`] as fragments, as the frames come.

mod fragmented;
mod progressive;
mod streaming;

pub use fragmented::{EncodeError, FragmentedEncoder};
pub use progressive::{Encoded, Encoder};
pub use streaming::{StreamingEncodeError, StreamingEncoder};

use super::Stream;
use crate::bitrate::{avg_bitrate, max_bitrate};
use crate::movie::AudioTrack;

/// The encoder of raw frames of the stream `config` asks for.
fn raw_encoder(config: chelys_aac::Config) -> Result<chelys_aac::Encoder, chelys_aac::ConfigError> {
    chelys_aac::Encoder::new(config.framing(chelys_aac::Framing::Raw))
}

/// The samples that the track's edit leaves out of a decoder's output
/// before the input: the encoder's [delay](chelys_aac::Encoder::delay).
//
// Spec reading: under SBR, ISO/IEC 14496-3 has the composition time apply
// to the 963rd sample of each composition unit, the decoder's SBR adding a
// delay of 962 samples that "shall" be "taken into account when presenting
// the composition unit" (clause 1.6.7.2, Table 1.34), and ISO/IEC 14496-14
// says that the timestamps apply to the backwards-compatible decoding, of
// the AAC alone (Annex A, informative): read so, the edit would leave out
// 962 samples fewer than the delay, 2625 of 3587. It leaves out the whole
// delay, as ffmpeg and GStreamer read the file. Settled by decoding with
// ffmpeg, and GStreamer (`qtdemux`, `avdec_aac`, `audiosegmentclip`; black
// box): neither takes the 962 samples into account, and each presents the
// input in place, sample for sample of the decoded frames in ffmpeg's,
// with the whole delay left out; with 2625 left out, each presented it 962
// samples late, its last 962 samples cut. The conformance test is
// `ffmpeg_and_gstreamer_trim_the_he_aac_delay_by_the_edit_list`.
//
// FAAD2 2.11.4 (black box) reads the file as the standard does: it takes
// the 962 samples out of its output, so that it presents the input 962
// samples early, its first 962 samples left out and as many of the padding
// after it, sample for sample of what it decodes of the frames in ADTS
// from the whole delay and 962 samples on. With 2625 left out, it
// presented the input in place, and ffmpeg and GStreamer 962 samples late.
// The conformance test is
// `ffmpeg_and_faad_decode_short_he_aac_mp4_files_to_their_length`.
fn edit_delay(encoder: &chelys_aac::Encoder) -> u32 {
    encoder.delay() as u32
}

impl Stream {
    /// The track of the stream's frames, of `sizes`, coded at a constant
    /// rate if `constant_rate`, whose edit leaves out `delay`: its
    /// `ES_Descriptor`'s bitrates measured on the frames.
    //
    // Spec reading: avgBitrate "shall be set to zero" "For streams with
    // variable bitrate". A stream coded at a constant rate, the bit
    // reservoir (ISO/IEC 13818-7, clause 8.2.3.2) letting its frames vary
    // about the mean, is not one: its average is given, measured over the
    // stream. Rate::is_constant decides which a stream is, so that a rate
    // of another kind is decided there.
    fn track_of_frames(&self, sizes: &[u32], constant_rate: bool, delay: u32) -> AudioTrack {
        let (frame_samples, sample_rate) = (self.frame_samples, self.sample_rate);
        let avg_bitrate = avg_bitrate(sizes, frame_samples, sample_rate);
        self.track(
            max_bitrate(sizes, frame_samples, sample_rate),
            if constant_rate { avg_bitrate } else { 0 },
            Some(delay),
        )
    }

    fn of(encoder: &chelys_aac::Encoder) -> Self {
        Self {
            sample_rate: encoder.sample_rate(),
            channels: encoder.channels() as u16,
            frame_samples: encoder.samples_per_frame() as u32,
            buffer_size: encoder.decoder_buffer_bytes(),
            audio_specific_config: encoder.audio_specific_config(),
            pre_roll: encoder.pre_roll() as u16,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use chelys_aac::{Config, Profile, Rate};

    use super::*;

    /// The track's roll distance is the encoder's pre-roll: 1 frame in
    /// AAC-LC, and under HE-AAC and HE-AAC v2 11, or 2 where every frame
    /// carries the headers.
    #[test]
    fn the_roll_distance_follows_the_pre_roll() {
        let rate = Rate::Constant {
            bits_per_second: 48_000,
        };
        let lc = Config::new(44_100, 2, rate);
        let he = lc.profile(Profile::He);
        let v2 = lc.profile(Profile::HeV2);
        let cases = [
            (lc, 0, -1),
            (lc, 2048, -1),
            (he, 0, -11),
            (he, 4096, -11),
            (he, 2048, -2),
            (he, 1, -2),
            (v2, 0, -11),
            (v2, 2048, -2),
        ];
        for (config, samples, roll) in cases {
            let config = config.independent_frames_every(NonZeroU32::new(samples));
            let encoder = raw_encoder(config).unwrap();
            let track = Stream::of(&encoder).track(0, 0, None);
            assert_eq!(track.roll_distance, Some(roll), "{config:?}");
        }
    }
}

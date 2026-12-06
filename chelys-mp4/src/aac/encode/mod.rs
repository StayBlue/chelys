// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! chelys's own AAC encoder into an MP4 file: PCM coded by
//! [`chelys_aac::Encoder`] as raw frames, which the file holds as they are
//! coded, its track described as it is of any AAC stream (see
//! [`aac`](super)). An [`Encoder`] writes the file whole, and a
//! [`FragmentedEncoder`] as fragments, as the frames come.

mod fragmented;
mod progressive;

pub use fragmented::{EncodeError, FragmentedEncoder};
pub use progressive::{Encoded, Encoder};

use super::Stream;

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

// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! What an [`Encoder`](super::Encoder) is asked for, and its checks: a
//! [`Config`] is lowered to the stream's configuration only if every frame
//! the encoder could write is one the standard allows.

use std::fmt;
use std::num::NonZeroU32;

use super::adts::Flags;
use super::calibration;
use super::channel_configuration::ChannelConfiguration;
use super::ps::bitstream::Config as PsConfig;
use super::rate::Control;
use super::sampling_frequency::SamplingFrequency;
use super::sbr::bitstream::Header;
use super::sbr::stream::{
    MAX_SAMPLE_RATE as SBR_MAX_SAMPLE_RATE, MIN_SAMPLE_RATE as SBR_MIN_SAMPLE_RATE,
    SbrStreamEncoder, default_header,
};
use super::stream::StreamConfig;

/// The sample rates the encoder takes, in Hz: those that have a
/// `sampling_frequency_index` (Table 35), highest first.
pub const SAMPLE_RATES: [u32; 12] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
];

/// The profile of the stream, which chooses the tools it is coded with
/// (ISO/IEC 14496-3, clause 1.5.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Profile {
    /// AAC-LC: the Low Complexity profile of ISO/IEC 13818-7, at the
    /// sample rate of the input. The default.
    #[default]
    Lc,
    /// HE-AAC (High Efficiency AAC): AAC-LC at half the sample rate, which
    /// codes the lower part of the spectrum, and spectral band replication
    /// (SBR, ISO/IEC 14496-3, clause 4.6.18), which the decoder rebuilds
    /// the upper part from, at the sample rate of the input. For low
    /// bitrates, where it codes better than AAC-LC: at 44.1 and 48 kHz, it
    /// was measured ahead from 32 to 64 kbit/s in stereo, and at 24 and 32
    /// kbit/s in mono.
    ///
    /// It takes the sample rates from 16 to 48 kHz, any number of channels,
    /// and a constant or mean rate. Perceptual noise substitution is on by
    /// default (see [`Config::noise_substitution`]).
    He,
    /// HE-AAC v2: HE-AAC of one channel, the mix of a stereo input, with
    /// parametric stereo (PS, ISO/IEC 14496-3, Annex 8.A), from which the
    /// decoder rebuilds the two channels. For stereo at the lowest
    /// bitrates, where it codes better than HE-AAC: at 44.1 and 48 kHz, it
    /// was measured ahead at 24 and 32 kbit/s.
    ///
    /// It takes two channels, at the sample rates and rates that
    /// [`Profile::He`] takes. The parametric stereo is that of the
    /// baseline (Annex 8.A.4), which every decoder of the HE AAC v2
    /// profile decodes in full.
    HeV2,
}

impl Profile {
    /// Whether it codes with SBR.
    fn sbr(self) -> bool {
        self != Self::Lc
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Lc => "AAC-LC",
            Self::He => "HE-AAC",
            Self::HeV2 => "HE-AAC v2",
        })
    }
}

/// How the frames' lengths are chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Rate {
    /// A constant rate: frames as long as a channel of `bits_per_second`
    /// carries, give or take what the bit reservoir lends and keeps
    /// (clause 8.2.3.2), and padded with fill where it is full. The rate
    /// counts every byte written, ADTS headers and their CRC included.
    Constant { bits_per_second: u32 },
    /// A variable rate: each frame as long as it takes to keep the
    /// quantization noise of every band within what the psychoacoustic
    /// model allows it, raised by `noise_offset_db`, its channels then coded
    /// by the iteration loops in those bits, and any the loops leave spent
    /// on finer steps; but no shorter than a quarter
    /// of a frame at the rate such streams take on average at the offset,
    /// so that quiet passages that the model takes as inaudible are still
    /// coded, and no longer than the decoder's input buffer, or than 4608
    /// bytes in ADTS (see [`ConfigError::UnsupportedBitrate`]).
    ///
    /// The offset scales the noise each band is allowed by
    /// `10^(noise_offset_db / 10)`: above 0 it allows more noise and gives
    /// shorter frames, below 0 less. At 0 each band is allowed what Annex
    /// C's model allows it. At 44.1 kHz in stereo, music takes about 142
    /// kbit/s at 0 dB, 206 at -6 dB and 73 at 6 dB.
    ///
    /// The tools chosen by the rate are chosen for the whole stream by the
    /// offset. Perceptual noise substitution, where it is asked for, is
    /// used as at the constant rate such streams take on average at the
    /// offset. Up to 0 dB the threshold in quiet is lowered by 20 dB, as if
    /// the signal were played louder, so that quiet passages are coded
    /// further, and from 0 to 6 dB by less and less, and above by none. From
    /// 3.1 to 9.1 dB the threshold in quiet goes over from its reading as
    /// noise to its reading as printed, which allows more noise in the bands
    /// it governs, while the offset raises every band's allowance less; and
    /// from 3.8 to 7 dB intensity stereo comes in, a band at a time from the
    /// top. So a stream's length falls with the offset
    /// without a break, but for steps of a few percent as a band's coding
    /// changes; with perceptual noise substitution, it drops where that
    /// comes in.
    ///
    /// In ADTS each header's `adts_buffer_fullness` is 0x7FF, which says
    /// that the stream is of variable rate (clause 8.1.3.2.2).
    Variable { noise_offset_db: f64 },
    /// A mean rate: a variable rate whose noise offset is steered, frame by
    /// frame, toward keeping `bits_per_second` on average, ADTS headers and
    /// their CRC included. A frame's length follows its content, as at a
    /// variable rate, and the stream's, over some ten seconds, the rate.
    /// The steering only sets the frames to come: frames of silence, or of
    /// a quiet end, which take few bits at any offset, leave the stream
    /// short by what they do not take, and its first frames, before the
    /// steering has learnt what the content takes, can run over or under,
    /// so that a stream of a few seconds can miss the mean by much more
    /// than a long one. Under [`Profile::He`] and [`Profile::HeV2`], at
    /// rates within about 1.3 times the lowest accepted, frames cannot be
    /// made short enough, and long streams of music too run over the mean,
    /// at the lowest by up to about a fifth. The tools chosen by the rate
    /// are those of the variable rate whose nominal rate is
    /// `bits_per_second`, which takes the range of a constant rate.
    Mean { bits_per_second: u32 },
    /// A variable rate at `level`: a level of the [`quality`](crate::quality)
    /// scale that chelys's encoders share, from 0 to
    /// [`MAX_LEVEL`](crate::quality::MAX_LEVEL), higher for better quality.
    ///
    /// It is [`Rate::Variable`] with the noise offset the level maps to,
    /// chosen so that at 44.1 kHz, in one channel and in two, a level gives
    /// about the quality the scale says; level 100, the best of the scale,
    /// lies above it. Music in stereo averages about 115 kbit/s at level
    /// 50, 161 at 80 and 226 at 100. Configurations of more channels take
    /// the offsets of two, and the other sampling frequencies from 32 kHz up
    /// those of 44.1 kHz, so that there a level gives the scale's quality
    /// only roughly: near it at 48 kHz, and expected to be near it at 32
    /// kHz, though not measured there. The sampling frequencies below 32 kHz
    /// take lower offsets, which allow less noise; the quality there is
    /// still far below the scale's, and a higher level still raises it.
    //
    // The offsets are calibrated with PEAQ at 44.1 kHz in one channel and
    // in two (see `calibration`, with grades at other sampling
    // frequencies). At 32 kHz the grades are expected to be near the
    // scale's, but have not been measured. At the lower
    // sampling frequencies PEAQ grades every stream far lower.
    Quality { level: u8 },
}

impl Rate {
    /// Whether the stream is coded at a constant rate: the frames' lengths
    /// vary about their mean only as the bit reservoir lends and keeps bits.
    /// An MP4 file gives the measured average of such a stream, and none for
    /// a stream of variable rate (see `chelys-mp4`).
    pub fn is_constant(self) -> bool {
        match self {
            Self::Constant { .. } => true,
            Self::Variable { .. } | Self::Mean { .. } | Self::Quality { .. } => false,
        }
    }
}

/// How each frame is given to the [`FrameSink`](super::FrameSink).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Framing {
    /// Each frame in an `adts_frame()`, whose header tells a decoder all it
    /// needs (clause 8.1.3): a stream that plays as it is, as an `.aac`
    /// file does.
    #[default]
    Adts,
    /// Each frame as its `raw_data_block()` alone, for a container that
    /// keeps the frames apart and carries the
    /// [`Encoder::audio_specific_config`](super::Encoder::audio_specific_config),
    /// such as an MPEG-4 file.
    Raw,
}

/// What to encode, and how: the sample rate, channels and rate, and options
/// set by the methods that take and return it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    sample_rate: u32,
    channels: usize,
    rate: Rate,
    profile: Profile,
    framing: Framing,
    flags: Flags,
    crc: bool,
    /// As asked, or the profile's default.
    noise_substitution: Option<bool>,
    data_stream_bytes_per_frame: usize,
    independent_frames_every: Option<NonZeroU32>,
}

/// A [`Config`] lowered to what codes it: the configuration of the AAC
/// stream, at half the sample rate under SBR, and of SBR, if coded, with
/// that of its parametric stereo, if any.
pub(super) struct Lowered {
    pub stream: StreamConfig,
    pub sbr: Option<(Header, Option<(PsConfig, usize)>)>,
}

/// The parametric stereo of [`Profile::HeV2`]: IID in 20 bands, ICC in 10,
/// both in one envelope a frame.
//
// Graded with PEAQ (black box) against other baseline configurations and
// 2 and 4 envelopes, on the tuning set at 44.1 and 48 kHz, at 24 and 32
// kbit/s: 2 envelopes lost 0.05 to 0.1, IID in 20 bands with ICC in 10
// gained about 0.01 to 0.03 over both in 20 at 24 kbit/s and was level at
// 32; the fine IID grid gained nothing.
const PARAMETRIC_STEREO: (PsConfig, usize) = (
    PsConfig {
        iid_mode: 1,
        icc_mode: 0,
    },
    1,
);

impl Config {
    /// A configuration of `channels` channels, in ADTS: 1 (mono), 2
    /// (stereo), 3, 4, 5, 6 (5.1) or 8 (7.1), each coded as the
    /// `channel_configuration` of as many speakers (Table 42), and 8 as
    /// configuration 7, which ISO/IEC 14496-3 names "7.1 Front". 7
    /// channels have none, and are refused. [`Encoder::new`] checks it.
    ///
    /// The input gives the channels in the order the stream sends them:
    /// that of the configuration's elements, and in a channel pair, left
    /// before right. The low frequency enhancement channel (LFE) comes
    /// last, and only its lowest frequencies are coded: the 12 lowest of
    /// the 1024 lines of its spectrum, up to 281 Hz at 48 kHz (clause
    /// 8.4.1).
    ///
    /// | `channels` | Order |
    /// |---|---|
    /// | 1 | center |
    /// | 2 | left, right |
    /// | 3 | center, left, right |
    /// | 4 | center, left, right, rear surround |
    /// | 5 | center, left, right, left surround, right surround |
    /// | 6 | center, left, right, left surround, right surround, LFE |
    /// | 8 | center, left center, right center, left, right, left surround, right surround, LFE |
    ///
    /// In 7.1, Table 42 names the first pair the "left, right center front
    /// speakers" and the second the "left, right outside front speakers";
    /// Table 1.23 of ISO/IEC 14496-3 names them the "left, right front
    /// center speakers" and the "left, right front speakers". In 4
    /// channels, Table 42 names the pair the "left, right center front
    /// speakers" and the last channel the "rear surround"; Table 1.23 names
    /// them the "left, right front speakers" and the "rear center
    /// speakers".
    ///
    /// [`Encoder::new`]: super::Encoder::new
    //
    // Spec reading: Table 42 lists each configuration's elements "in order
    // received", and the speakers each maps to, those of a
    // `channel_pair_element()` as "left, right": its first channel is the
    // left, as clause 1.6.3.5 of ISO/IEC 14496-3 says outright ("the first
    // channel element that occurs within the channel pair maps to the next
    // speaker listed"). Settled by decoding with ffmpeg (black box): it
    // gives each input channel whole in one of its output channels, at its
    // level and sign, in the layout it names, its channels in its order:
    //
    // | `channels` | ffmpeg's layout | Its channels, from the input's |
    // |---|---|---|
    // | 3 | 3.0 | FL left, FR right, FC center |
    // | 4 | 4.0 | FL left, FR right, FC center, BC rear surround |
    // | 5 | 5.0 | FL left, FR right, FC center, BL left surround, BR right surround |
    // | 6 | 5.1 | FL left, FR right, FC center, LFE, BL left surround, BR right surround |
    // | 8 | 7.1 | FL left center, FR right center, FC center, LFE, BL left surround, BR right surround, SL left, SR right |
    //
    // ffmpeg names configuration 7 otherwise than both standards: as its
    // "7.1", whose front left and right, FL and FR, carry the first pair,
    // the left and right center front speakers of Table 42, and whose side
    // left and right, SL and SR, the second, its outside front speakers.
    // The conformance test is
    // `ffmpeg_maps_each_channel_of_configurations_3_to_7`.
    //
    // FAAD2 (black box) also gives each input channel whole in one of its
    // output channels, at its level and sign, but names none of them in
    // its raw output, so it does not settle which channel of a pair is the
    // left: it gives those of 5.1 in ffmpeg's order, and those of the other
    // configurations in the order the stream sends them, the input's; the
    // conformance test is
    // `faad_maps_each_channel_of_configurations_3_to_7`.
    pub fn new(sample_rate: u32, channels: usize, rate: Rate) -> Self {
        Self {
            sample_rate,
            channels,
            rate,
            profile: Profile::default(),
            framing: Framing::default(),
            flags: Flags::default(),
            crc: false,
            noise_substitution: None,
            data_stream_bytes_per_frame: 0,
            independent_frames_every: None,
        }
    }

    /// How the frames' lengths are chosen.
    pub fn rate(&self) -> Rate {
        self.rate
    }

    /// Codes the stream in `profile`: AAC-LC, the default, HE-AAC or HE-AAC
    /// v2. The sample rate is that of the input and of the decoded output
    /// in every profile; HE-AAC and HE-AAC v2 code AAC-LC at half of it.
    pub fn profile(mut self, profile: Profile) -> Self {
        self.profile = profile;
        self
    }

    /// How each frame is given: in ADTS, the default, or raw.
    pub fn framing(mut self, framing: Framing) -> Self {
        self.framing = framing;
        self
    }

    /// Protects each ADTS frame's header and the start of its audio with a
    /// CRC-16 check word, which decoders may check to detect errors: the
    /// first 192 bits of each channel element and the first 128 of the
    /// second channel of a pair, and all of any data stream element (clause
    /// 8.1.3.2.1). The word's 16 bits count towards the rate. ADTS only.
    pub fn crc(mut self, on: bool) -> Self {
        self.crc = on;
        self
    }

    /// Codes noise-like bands by perceptual noise substitution (ISO/IEC
    /// 14496-3, clause 4.6.13) where bits are few: sends the energy of their
    /// noise in place of their lines, for the decoder to generate noise of
    /// that energy in their place, which saves bits for the bands that need
    /// them. Off by default for [`Profile::Lc`], on for [`Profile::He`] and
    /// [`Profile::HeV2`].
    ///
    /// It is used at rates of up to 1.3 bits for each sample of each
    /// channel but the LFE, about 115 kbit/s in stereo at 44.1 kHz, above
    /// which it costs more than it saves; at a variable rate, where the
    /// rate it is taken as is (see [`Rate::Variable`]). Under HE-AAC and
    /// HE-AAC v2, up to 1.75 bits for each sample of the AAC-LC they code at
    /// half the sample rate, a pair counted as one and a half channels: about
    /// 57 kbit/s in stereo at 44.1 kHz, and 38 in mono.
    ///
    /// Perceptual noise substitution is a tool of MPEG-4 AAC, which MPEG-2
    /// AAC does not have: where it is used, each ADTS header says that the
    /// stream is MPEG-4 (`ID` 0), and a decoder of MPEG-2 AAC alone may not
    /// decode it. The headers of [`Profile::He`] and [`Profile::HeV2`],
    /// which are MPEG-4's, say so whether it is used or not. Raw frames are
    /// described by the
    /// [`Encoder::audio_specific_config`](super::Encoder::audio_specific_config),
    /// which is MPEG-4's either way.
    pub fn noise_substitution(mut self, on: bool) -> Self {
        self.noise_substitution = Some(on);
        self
    }

    /// Sets each ADTS header's `private_bit`, which ISO/IEC 11172-3 defines
    /// as a "Bit for private use", which "will not be used in the future by
    /// ISO/IEC" (clause 8.1.3.2.2 refers to it). ADTS only.
    pub fn private_bit(mut self, on: bool) -> Self {
        self.flags.private_bit = on;
        self
    }

    /// Sets each ADTS header's `original_copy`. ADTS only.
    ///
    /// The standard defines it by reference to ISO/IEC 11172-3's
    /// `copyright`, which is set where the stream is copyright protected,
    /// though its name is that of 11172-3's `original/copy` (clauses
    /// 8.1.3.2.2 and 8.1.2.2.2): the bit is set as asked, and what it
    /// marks is left to the reader.
    pub fn original_copy(mut self, on: bool) -> Self {
        self.flags.original_copy = on;
        self
    }

    /// Sets each ADTS header's `home`. ADTS only.
    ///
    /// The standard defines it by reference to ISO/IEC 11172-3's
    /// `original/copy`, which is set where the stream is an original rather
    /// than a copy (clauses 8.1.3.2.2 and 8.1.2.2.2).
    pub fn home(mut self, on: bool) -> Self {
        self.flags.home = on;
        self
    }

    /// Gives each frame up to `bytes` bytes of data, from the bytes queued
    /// with [`Encoder::push_data_stream`], in data stream elements (clause
    /// 8.6) after its audio, which then has as many bits fewer, and some
    /// more for the elements' fields: 16 bits an element, 24 from 255
    /// bytes, and an element for each 510. A frame with less data queued
    /// keeps the rest for audio. At most as many as the rate brings each
    /// frame beyond the shortest: at a mean rate, its mean, and at a
    /// variable rate, the rate it is taken as for the tools it chooses (see
    /// [`Rate::Variable`]).
    ///
    /// The elements carry one data stream, with the `element_instance_tag`
    /// 0, its bytes unaligned (`data_byte_align_flag` 0). A decoder ignores
    /// them, or gives their bytes, "any additional data, e.g. auxiliary
    /// information, that is not part of the audio information itself"
    /// (clause 8.6.2), in order; as each frame says how many it carries,
    /// they need no framing of their own to be told from the audio.
    ///
    /// [`Encoder::push_data_stream`]: super::Encoder::push_data_stream
    pub fn data_stream_bytes_per_frame(mut self, bytes: usize) -> Self {
        self.data_stream_bytes_per_frame = bytes;
        self
    }

    /// Under [`Profile::He`] and [`Profile::HeV2`], has a frame carry the
    /// header of SBR, and under HE-AAC v2 that of parametric stereo, about
    /// every `samples` samples of each channel, so that a decoder that
    /// starts at the frame decodes SBR, and parametric stereo, from its
    /// start, as where a stream is cut into segments that a decoder may
    /// start at. `None`, the default, has every 10th frame from the first
    /// carry them.
    ///
    /// The frames counted are those of audio, from the stream's start, and
    /// their samples are those they decode to, at the sample rate,
    /// [`delay`](super::Encoder::delay) included: frame `n` decodes to the
    /// samples from `2048 n` to `2048 (n + 1)`. The frame that carries the
    /// headers is the one whose start is nearest each multiple of
    /// `samples`, the later where two are as near, as `chelys-mp4` ends
    /// fragments of a duration in samples: at 44.1 kHz, a period of six
    /// seconds, 264600 samples, is mostly 129 frames, and 130 every fifth
    /// period or so, and stays in step with the multiples. A period of `k`
    /// frames is `k` times 2048, and a period of 2048 or less has every
    /// frame carry the headers, so that a decoder can start at any frame,
    /// and the [pre-roll](super::Encoder::pre_roll) is 2 frames instead of
    /// 11.
    ///
    /// Such a frame codes nothing in time from the frames before it: its
    /// first envelope and noise floor of SBR, and its parameters of
    /// parametric stereo, are coded in frequency. The headers every 10
    /// frames go on, counted from the last frame that carried them, so that
    /// the frames that carry them are no more than 10 apart; the count may
    /// still reach the frame right before a chosen one. The headers, and
    /// the values coded in frequency, take some of the bits of each such
    /// frame from AAC-LC, and the rate still holds: at a constant rate
    /// frame by frame, and at a mean rate as its steering learns their
    /// cost, as it learns the content's. But a frame can be no shorter than
    /// these make it: where every frame carries the headers, a mean rate
    /// within about 1.6 times the lowest accepted is not held, however long
    /// the stream. At the lowest, music at 44.1 kHz runs over it by up
    /// to a third.
    ///
    /// A decoder that starts at such a frame still starts with its filter
    /// banks, and the state of its SBR and parametric stereo, empty: the
    /// frame is independent of the bytes before it, not of the audio, and
    /// the start of its output is not the whole stream's (see
    /// [`Encoder::pre_roll`](super::Encoder::pre_roll)).
    ///
    /// In [`Profile::Lc`], the option changes nothing: every frame of
    /// AAC-LC carries all a decoder needs to start at it but the frame
    /// before, whose window it overlaps.
    //
    // Settled by decoding with ffmpeg and FAAD2 (black box): segments of
    // HE-AAC, in mono and stereo, and of HE-AAC v2, in ADTS, at a constant
    // and a mean rate, cut at the frames chosen, none of them every 10th,
    // decode with nothing logged, with the high band at the whole stream's
    // level, and under HE-AAC v2 in a stereo image, within 2560 and 3840
    // samples of their start; cut at the same frames without the option,
    // both decode AAC-LC alone until the next header, and FAAD2 takes a
    // segment of HE-AAC v2 for mono and stops there with an error. The
    // conformance test is `segments_decode_sbr_and_ps_from_their_start` in
    // `chelys-conformance`'s `aac_segments`.
    pub fn independent_frames_every(mut self, samples: Option<NonZeroU32>) -> Self {
        self.independent_frames_every = samples;
        self
    }

    /// Whether [`Encoder::new`] takes this configuration.
    ///
    /// # Errors
    ///
    /// As [`Encoder::new`].
    ///
    /// [`Encoder::new`]: super::Encoder::new
    pub fn check(&self) -> Result<(), ConfigError> {
        self.lower().map(|_| ())
    }

    pub(super) fn channels(&self) -> usize {
        self.channels
    }

    pub(super) fn data_stream_bytes(&self) -> usize {
        self.data_stream_bytes_per_frame
    }

    pub(super) fn independent_period(&self) -> Option<NonZeroU32> {
        self.independent_frames_every
    }

    /// What codes the stream, if it is one that can be coded.
    pub(super) fn lower(&self) -> Result<Lowered, ConfigError> {
        let (sample_rate, profile) = (self.sample_rate, self.profile);
        let sampling_frequency = SamplingFrequency::from_hz(sample_rate)
            .ok_or(ConfigError::UnsupportedSampleRate { sample_rate })?;
        let channel_configuration = ChannelConfiguration::from_channels(self.channels).ok_or(
            ConfigError::UnsupportedChannels {
                channels: self.channels,
            },
        )?;
        if self.framing == Framing::Raw && (self.crc || self.flags != Flags::default()) {
            return Err(ConfigError::AdtsOnly);
        }
        // The AAC stream: under SBR, at half the sample rate, and of one
        // channel under parametric stereo.
        let (sampling_frequency, channel_configuration, ps) = match profile {
            Profile::Lc => (sampling_frequency, channel_configuration, None),
            Profile::He | Profile::HeV2 => {
                if !(SBR_MIN_SAMPLE_RATE..=SBR_MAX_SAMPLE_RATE).contains(&sample_rate) {
                    return Err(ConfigError::ProfileSampleRate {
                        profile,
                        sample_rate,
                    });
                }
                let half = SamplingFrequency::from_hz(sample_rate / 2)
                    .expect("half of a rate from 16 to 48 kHz");
                if profile == Profile::He {
                    (half, channel_configuration, None)
                } else if self.channels == 2 {
                    (half, ChannelConfiguration::Mono, Some(PARAMETRIC_STEREO))
                } else {
                    return Err(ConfigError::ProfileChannels {
                        profile,
                        channels: self.channels,
                    });
                }
            }
        };
        let mut config = StreamConfig {
            sampling_frequency,
            channel_configuration,
            bits_per_second: 0,
            control: Control::Constant,
            framing: self.framing,
            flags: self.flags,
            crc_protected: self.crc,
            noise_substitution: self.noise_substitution.unwrap_or(profile.sbr()),
            sbr_core: profile.sbr(),
        };
        let rate = match self.rate {
            Rate::Variable { .. } | Rate::Quality { .. } if profile.sbr() => {
                return Err(ConfigError::ProfileRate { profile });
            }
            Rate::Quality { level } => {
                if level > crate::quality::MAX_LEVEL {
                    return Err(ConfigError::QualityLevel { level });
                }
                Rate::Variable {
                    noise_offset_db: calibration::noise_offset_db(
                        level,
                        self.channels,
                        sample_rate,
                    ),
                }
            }
            rate => rate,
        };
        let bits_per_second = match rate {
            Rate::Constant { bits_per_second } => bits_per_second,
            Rate::Quality { .. } => unreachable!("lowered to a variable rate"),
            Rate::Variable { noise_offset_db } => {
                if !noise_offset_db.is_finite() {
                    return Err(ConfigError::NoiseOffset { noise_offset_db });
                }
                config.control = Control::Variable { noise_offset_db };
                config.nominal_bits_per_second(noise_offset_db)
            }
            Rate::Mean { bits_per_second } => {
                config.control = Control::Mean;
                bits_per_second
            }
        };
        config.bits_per_second = bits_per_second;
        let unsupported = |config: &StreamConfig| ConfigError::UnsupportedBitrate {
            bits_per_second,
            min: match profile {
                Profile::Lc => config.min_bits_per_second(),
                Profile::He | Profile::HeV2 => sbr_min_bits_per_second(config, ps),
            },
            max: config.max_bits_per_second(),
        };
        if !config.is_valid() {
            return Err(unsupported(&config));
        }
        let sbr = if profile.sbr() {
            let header = sbr_header(&config, ps).ok_or_else(|| unsupported(&config))?;
            // A stream under SBR carries no data streams: its payloads take
            // the bits they would.
            if self.data_stream_bytes_per_frame > 0 {
                return Err(ConfigError::DataStreamTooLong {
                    bytes_per_frame: self.data_stream_bytes_per_frame,
                    max: 0,
                });
            }
            Some((header, ps))
        } else {
            let max = config.max_data_stream_bytes();
            if self.data_stream_bytes_per_frame > max {
                return Err(ConfigError::DataStreamTooLong {
                    bytes_per_frame: self.data_stream_bytes_per_frame,
                    max,
                });
            }
            None
        };
        Ok(Lowered {
            stream: config,
            sbr,
        })
    }
}

/// The SBR header of the AAC stream `config` with parametric stereo of
/// `ps`, if any, if the stream can be coded at its rate.
fn sbr_header(config: &StreamConfig, ps: Option<(PsConfig, usize)>) -> Option<Header> {
    let header = default_header(config)?;
    SbrStreamEncoder::check(*config, header, ps).ok()?;
    Some(header)
}

/// The lowest rate at which the AAC stream `config` can be coded with SBR,
/// and parametric stereo of `ps`, if any: that of the shortest payloads of
/// SBR besides the shortest frame of the AAC stream; or its highest rate,
/// if none.
fn sbr_min_bits_per_second(config: &StreamConfig, ps: Option<(PsConfig, usize)>) -> u32 {
    let at = |bits_per_second| StreamConfig {
        bits_per_second,
        ..*config
    };
    let (mut refused, mut accepted) = (
        config.min_bits_per_second() - 1,
        config.max_bits_per_second(),
    );
    if sbr_header(&at(accepted), ps).is_none() {
        return accepted;
    }
    // The shortest payloads take no fewer bits at a higher rate.
    while accepted - refused > 1 {
        let mid = refused + (accepted - refused) / 2;
        if sbr_header(&at(mid), ps).is_some() {
            accepted = mid;
        } else {
            refused = mid;
        }
    }
    accepted
}

/// Why a [`Config`] cannot be encoded.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ConfigError {
    /// The sample rate is not one of [`SAMPLE_RATES`].
    UnsupportedSampleRate { sample_rate: u32 },
    /// No channel configuration has as many channels (see [`Config::new`]).
    UnsupportedChannels { channels: usize },
    /// The bitrate is outside the range, from `min` to `max`, of the sample
    /// rate, channels and framing: below the bits of the shortest frame, or
    /// above those of the decoder's input buffer, 6144 a channel, the
    /// low frequency enhancement channel not counted (clauses 8.2.3.1 and
    /// 8.2.3.3), or in ADTS those of a frame of 4608 bytes where they are
    /// fewer, as in 7.1; less a byte for the bit reservoir. Under HE-AAC and
    /// HE-AAC v2, those of the AAC-LC they code, at half the sample rate,
    /// and `min` the lowest rate whose frames also carry the shortest data
    /// of SBR, and of parametric stereo.
    //
    // 4608 bytes is the longest ADTS frame FAAD2 decodes: see the
    // `Spec reading:` at `reservoir::MAX_ADTS_FRAME_LEN`, and its
    // conformance test `faad_decodes_no_frame_longer_than_4608_bytes`.
    UnsupportedBitrate {
        bits_per_second: u32,
        min: u32,
        max: u32,
    },
    /// The CRC or a header flag was asked for in [`Framing::Raw`], whose
    /// frames have no ADTS header to carry them.
    AdtsOnly,
    /// More bytes of data streams a frame were asked for than the rate
    /// brings each frame beyond the shortest, `max`: 0 under HE-AAC and
    /// HE-AAC v2, whose frames carry none.
    DataStreamTooLong { bytes_per_frame: usize, max: usize },
    /// The noise offset of [`Rate::Variable`] is not a finite number.
    NoiseOffset { noise_offset_db: f64 },
    /// The level of [`Rate::Quality`] is above
    /// [`MAX_LEVEL`](crate::quality::MAX_LEVEL).
    QualityLevel { level: u8 },
    /// The sample rate is one that the profile does not take: HE-AAC and
    /// HE-AAC v2 take those from 16 to 48 kHz.
    ProfileSampleRate { profile: Profile, sample_rate: u32 },
    /// The number of channels is one that the profile does not take: HE-AAC
    /// v2 takes two.
    ProfileChannels { profile: Profile, channels: usize },
    /// The rate is one that the profile does not take: HE-AAC and HE-AAC
    /// v2 take a constant or a mean rate, not a variable one.
    ProfileRate { profile: Profile },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedSampleRate { sample_rate } => {
                write!(f, "unsupported sample rate: {sample_rate}")
            }
            Self::UnsupportedChannels { channels } => {
                write!(f, "unsupported number of channels: {channels}")
            }
            Self::UnsupportedBitrate {
                bits_per_second,
                min,
                max,
            } => write!(
                f,
                "unsupported bitrate: {bits_per_second} bit/s, not {min} to {max} bit/s"
            ),
            Self::AdtsOnly => write!(
                f,
                "raw frames have no ADTS header to carry its CRC or flags"
            ),
            Self::DataStreamTooLong {
                bytes_per_frame,
                max,
            } => write!(
                f,
                "{bytes_per_frame} bytes of data streams a frame exceed the {max} the bitrate \
                 brings each frame beyond the shortest"
            ),
            Self::NoiseOffset { noise_offset_db } => {
                write!(
                    f,
                    "the noise offset is not a finite number: {noise_offset_db}"
                )
            }
            Self::QualityLevel { level } => write!(
                f,
                "the level of quality is above {}: {level}",
                crate::quality::MAX_LEVEL
            ),
            Self::ProfileSampleRate {
                profile,
                sample_rate,
            } => write!(
                f,
                "{profile} takes sample rates from 16000 to 48000 Hz, not {sample_rate}"
            ),
            Self::ProfileChannels { profile, channels } => {
                write!(f, "{profile} takes two channels, not {channels}")
            }
            Self::ProfileRate { profile } => {
                write!(
                    f,
                    "{profile} takes a constant or a mean rate, not a variable one"
                )
            }
        }
    }
}

impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Encoder;

    fn config(framing: Framing) -> Config {
        Config::new(
            48_000,
            2,
            Rate::Constant {
                bits_per_second: 96_000,
            },
        )
        .framing(framing)
    }

    #[test]
    fn every_adts_header_carries_the_flags() {
        let config = config(Framing::Adts)
            .private_bit(true)
            .original_copy(false)
            .home(true);
        let mut encoder = Encoder::new(config).unwrap();
        let mut frames = Vec::new();
        let mut out = |frame: &[u8]| frames.push(frame.to_vec());
        encoder
            .encode_interleaved(&[0.0f32; 2 * 4096], &mut out)
            .unwrap();
        encoder.finish(&mut out);
        assert_eq!(frames.len(), 5);
        for frame in frames {
            // private_bit is bit 22, original_copy 26 and home 27.
            assert_eq!(frame[2] & 0b10, 0b10);
            assert_eq!((frame[3] >> 4) & 0b11, 0b01);
        }
    }

    #[test]
    fn a_frame_carries_at_most_what_the_rate_brings_beyond_the_shortest() {
        // 256 bytes a frame, of which the header takes 7, or 9 with the
        // CRC, and a pair of silent channels that share their window, with
        // its id_syn_ele, ID_END and the data stream element's fields, 62
        // bits, within 8 bytes with the data.
        let max = config(Framing::Adts)
            .lower()
            .unwrap()
            .stream
            .max_data_stream_bytes();
        assert_eq!(max, 256 - 7 - 8);
        let with_crc = config(Framing::Adts).crc(true).lower().unwrap().stream;
        assert_eq!(with_crc.max_data_stream_bytes(), 256 - 9 - 8);
        for framing in [Framing::Adts, Framing::Raw] {
            let ok = config(framing).data_stream_bytes_per_frame(max);
            assert_eq!(ok.check(), Ok(()));
        }
        let over = config(Framing::Adts).data_stream_bytes_per_frame(max + 1);
        assert_eq!(
            over.check(),
            Err(ConfigError::DataStreamTooLong {
                bytes_per_frame: max + 1,
                max
            })
        );
    }

    /// The `ID` bit of each ADTS frame of a stereo stream at 44.1 kHz at
    /// `kbps` in `profile`, with perceptual noise substitution if `noise`: 1
    /// for MPEG-2 AAC, 0 for MPEG-4.
    fn ids(profile: Profile, kbps: u32, noise: bool) -> Vec<u8> {
        let config = Config::new(
            44_100,
            2,
            Rate::Constant {
                bits_per_second: kbps * 1000,
            },
        )
        .profile(profile)
        .noise_substitution(noise);
        let mut encoder = Encoder::new(config).unwrap();
        let mut frames = Vec::new();
        let mut out = |frame: &[u8]| frames.push(frame.to_vec());
        encoder
            .encode_interleaved(&[0.0f32; 2 * 4096], &mut out)
            .unwrap();
        encoder.finish(&mut out);
        // The bit after the 12 bits of the syncword.
        frames.iter().map(|frame| (frame[1] >> 3) & 1).collect()
    }

    #[test]
    fn noise_substitution_makes_the_stream_mpeg_4_where_it_is_used() {
        assert!(ids(Profile::Lc, 96, false).iter().all(|&id| id == 1));
        assert!(ids(Profile::Lc, 96, true).iter().all(|&id| id == 0));
        // 1.3 bits a sample, 114.66 kbit/s, and no more.
        assert!(ids(Profile::Lc, 114, true).iter().all(|&id| id == 0));
        assert!(ids(Profile::Lc, 115, true).iter().all(|&id| id == 1));
    }

    #[test]
    fn he_aac_is_mpeg_4_whatever_its_core_uses() {
        for profile in [Profile::He, Profile::HeV2] {
            for (kbps, noise) in [(32, true), (32, false), (64, true)] {
                let ids = ids(profile, kbps, noise);
                assert!(!ids.is_empty() && ids.iter().all(|&id| id == 0));
            }
        }
    }

    #[test]
    fn raw_frames_have_no_header_for_the_crc_or_flags() {
        assert_eq!(config(Framing::Raw).check(), Ok(()));
        assert_eq!(config(Framing::Raw).home(false).check(), Ok(()));
        for config in [
            config(Framing::Raw).crc(true),
            config(Framing::Raw).private_bit(true),
            config(Framing::Raw).original_copy(true),
            config(Framing::Raw).home(true),
        ] {
            assert_eq!(config.check(), Err(ConfigError::AdtsOnly));
        }
    }
}

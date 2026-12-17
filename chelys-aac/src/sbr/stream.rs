// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! A stream of AAC-LC with SBR (ISO/IEC 14496-3, 4.B.18.1, Figure
//! 4.B.15): PCM at the SBR tool's sampling frequency, downsampled to half
//! of it for the AAC core, each frame's elements followed by their SBR
//! payloads.
//!
//! In ADTS, the stream is signalled implicitly (1.6.5.2): its headers are
//! those of the AAC core, at half the sampling frequency, and a decoder of
//! the HE AAC profile finds the SBR payloads in its frames.

use std::num::NonZeroU32;

use chelys_core::__private::independent;

use super::bitstream::Header;
use super::encoder::{ElementEncoder, GRID_SHARE, HEADER_INTERVAL, SUBBAND_SAMPLES};
use super::frequency::{BandError, BandParameters, BandTables};
use super::qmf::DOWNSAMPLER_DELAY;
use crate::audio_specific_config;
use crate::channel_configuration::{ChannelConfiguration, ElementKind};
use crate::ps::bitstream::Config as PsConfig;
use crate::ps::encoder::Encoder as PsEncoder;
use crate::raw_data_block::fill::SbrFill;
use crate::stream::{FRAME_SAMPLES, FrameSink, StreamConfig, StreamEncoder, StreamEnd};

/// The samples by which a decoder's output lags the encoder's input, at
/// the SBR tool's sampling frequency: those of the downsampler
/// ([`DOWNSAMPLER_DELAY`]), of the AAC core ([`DELAY`] of its samples, twice
/// as many of the output's), and of the decoder's QMF banks
/// ([`DECODER_DELAY`]).
///
/// [`DELAY`]: crate::DELAY
pub const DELAY: usize = DOWNSAMPLER_DELAY + 2 * crate::DELAY + DECODER_DELAY;

/// The samples by which the decoder's QMF banks delay the AAC core's
/// output, at the SBR tool's sampling frequency: its analysis bank's
/// window, the low band's delay by `tHFGen - tHFAdj` subband samples, and
/// its synthesis bank's window (4.6.18.5, Figure 4.47).
///
/// Settled by decoding with ffmpeg and FAAD2 (black box): the output of
/// both lags the input by [`DELAY`], 3587 samples, at each SBR sampling
/// frequency, in mono and stereo, for input that starts on an even sample
/// and on an odd one; `ffmpeg_decodes_sbr_at_twice_the_core_rate_in_time`
/// and `faad_decodes_sbr_at_twice_the_core_rate_in_time` in
/// `chelys-conformance`'s `aac_sbr`.
pub const DECODER_DELAY: usize = 962;

/// The lowest sampling frequency of SBR, in Hz, twice the core's.
pub const MIN_SAMPLE_RATE: u32 = 16_000;

/// The highest sampling frequency of SBR, in Hz, twice the core's: that
/// of the output of a decoder of the HE AAC profile at levels 2 to 4,
/// which above it gives its output at the core's sampling frequency, with
/// the downsampled SBR tool (ISO/IEC 14496-3, 1.6.5.3).
pub const MAX_SAMPLE_RATE: u32 = 48_000;

/// Why an [`SbrStreamEncoder`] cannot be made of a configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// The core's configuration is not [valid](StreamConfig::is_valid).
    Core,
    /// The SBR tool's sampling frequency, twice the core's, is outside
    /// [`MIN_SAMPLE_RATE`] to [`MAX_SAMPLE_RATE`].
    SampleRate,
    /// A field of the header does not fit its bits in `sbr_header()` (see
    /// [`Header::fits_its_fields`]).
    Field,
    /// The header's fields give no frequency band tables, or tables that
    /// break the requirements of 4.6.18.3.6.
    Bands(BandError),
    /// The bitrate does not bring each frame the bits of the shortest SBR
    /// payloads, with a header, besides the core's shortest frame.
    Bitrate,
    /// Parametric stereo is asked of a core that is not mono, in a
    /// configuration outside the baseline version, or of other than 1, 2
    /// or 4 envelopes a frame.
    ParametricStereo,
}

/// The header with which an [`SbrStreamEncoder`] codes the AAC core
/// `core` and SBR by default: the frequency band tables whose crossover
/// and upper end lie nearest those of the span that `SPANS` gives the
/// stream's rate (see `bands_near`), and the limiter off; or none, where
/// SBR is not coded at twice the core's sampling frequency, which lies
/// outside [`MIN_SAMPLE_RATE`] to [`MAX_SAMPLE_RATE`], or no tables can be
/// made there.
//
// Spec gap: 4.B.18 leaves the frequency range of SBR, and so the split of
// the bits between the AAC core and SBR, to the encoder, as it does the
// limiter's gains (4.6.18.7.5). `bs_limiter_gains` 3 (Table 4.115) turns the
// limiter off. Graded with PEAQ (black box, the tuning set of 51 tracks at
// 44.1 kHz, stereo at 48 kbit/s), it gained 0.125 over the default 2, the
// tonal tracks most: the limiter takes back a band's gain that the
// envelope asks for where the patched low band is sparser than the
// original's, which leaves the band too quiet and its peaks too bare
// (PEAQ's harmonic structure of the error, EHS, 0.745 against 0.543).
pub fn default_header(core: &StreamConfig) -> Option<Header> {
    let fs_sbr = 2 * core.sampling_frequency.hz();
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&fs_sbr) {
        return None;
    }
    let core = StreamConfig {
        sbr_core: true,
        ..*core
    };
    let rate = f64::from(core.bits_per_second) / core.rate_channels();
    let spans: &[Span] = match core.codes_noise() {
        true => &SPANS,
        false => &SPANS_WITHOUT_NOISE,
    };
    let span = (spans.iter())
        .rev()
        .find(|span| rate >= span.least_rate)
        .unwrap_or(&spans[0]);
    let freq_scale = match has_few_bits(&core) {
        true => FEW_BITS_FREQ_SCALE,
        false => BandParameters::DEFAULT_FREQ_SCALE,
    };
    Some(Header {
        limiter_gains: 3,
        ..Header::new(bands_near(fs_sbr, span, freq_scale)?, false)
    })
}

/// The rate, in bits per second, below which a stream of one element is
/// [coded for few bits](has_few_bits).
const FEW_BITS_PER_SECOND: u32 = 16_000;

/// `bs_freq_scale` where bits are few: 8 bands an octave, not 10.
const FEW_BITS_FREQ_SCALE: u8 = 3;

/// The most of its budget that a payload of four envelopes takes where bits
/// are few (see [`GRID_SHARE`]).
const FEW_BITS_GRID_SHARE: f64 = 0.6;

/// Whether SBR with the AAC core `core` is coded for few bits: in wider
/// bands, [`FEW_BITS_FREQ_SCALE`], so that more frames hold four envelopes,
/// and with more of the bits for those, [`FEW_BITS_GRID_SHARE`]. Streams of
/// more than one element are not, as none was graded.
//
// Spec gap: 4.B.18 leaves the frequency scale and the split of the bits to
// the encoder. In the bands of the default scale, four envelopes passed
// [`GRID_SHARE`] in many frames, which were left with one. Scored with ViSQOL
// (black box) on the tuning set of 51 tracks at 44.1 kHz, against that, this
// gained 0.08, 0.16, 0.21 and 0.11 in stereo at 8, 10, 12 and 14 kbit/s, 0.25
// and 0.06 in mono at 8 and 12, and 0.07, 0.17 and 0.08 with parametric stereo
// at 8, 12 and 14. PEAQ, most of whose grades lie near the end of its scale
// there, disagrees: it gave this 0.24 more in stereo at 8, but 0.03 to 0.13
// less at the others, and 0.17 less in stereo at 12 at 48 kHz, where ViSQOL
// gave it 0.16 more. ViSQOL is followed here, as PEAQ had also graded frames
// without lines above those with them at these rates (see [`GRID_SHARE`]).
// With no limit on four envelopes, means of 6 and 7 kbit/s ran 6 and 7% over.
fn has_few_bits(core: &StreamConfig) -> bool {
    core.channel_configuration.elements().len() == 1 && core.bits_per_second < FEW_BITS_PER_SECOND
}

/// A frequency range for SBR, from a rate up.
#[derive(Clone, Copy)]
struct Span {
    /// The least rate of the span, in bits per second for each channel
    /// ([counted](StreamConfig::rate_channels) for its rate).
    least_rate: f64,
    /// The crossover sought, in Hz.
    crossover_hz: f64,
    /// The upper end sought, in Hz.
    end_hz: f64,
}

/// The spans of SBR, where the core is coded by perceptual noise
/// substitution. SBR ends at about 18.9 kHz at most.
//
// Spec gap: chelys's own, tuned with PEAQ (black box) on the tuning set of
// 51 tracks at 44.1 kHz, the limiter off, against crossovers of 3.8 to
// 11.0 kHz and ends of 14.8 to 22.05 kHz. Stereo at 32 kbit/s (21.3 kbit/s
// a channel) and mono at 24 graded best at 5.9 to 17.6 kHz; stereo at 48
// and mono at 32 at 7.2 to 18.9 kHz. A higher crossover leaves the core more
// bits for each of its lines, and a higher end more treble, at the cost of
// SBR's bits and of the core's. The borders between the rows lie between
// the rates graded.
//
// Neighbouring crossovers grade apart by up to 0.27, as they patch the band
// from other subbands (PEAQ's harmonic structure of the error, EHS, tracks
// them), and no rule found in the patches foretells which grades best: the
// tables were graded one by one. At 48 kHz, where every crossover of 6.4 to
// 11.6 kHz ends at 18.4 kHz, stereo at 48 kbit/s graded 0.11 lower at 7.5
// kHz and 0.04 lower at 6.75 kHz than at 6.4 kHz, on 15 tracks; the middle
// row's crossover of 6.5 kHz lies nearest 6.4 kHz's tables at 48 kHz and
// still nearest 7.2 kHz's at 44.1 kHz, where those that end at 18.9 kHz
// start at 7.2 kHz.
//
// The last row's lies nearest 7.2 kHz's too, and 6.75 kHz's at 48 kHz: on 15
// tracks, stereo at 56 kbit/s graded 0.07 higher there than at 7.9 kHz, and
// at 48 kHz 0.05 higher than at 7.5 and 8.25 kHz. 6.4 kHz graded 0.02 higher
// still at 48 kHz, on 51 tracks, but ended the treble of 47 of them lower, by
// 0.02 kHz on average.
//
// Ends above 18.9 kHz graded higher still, by PEAQ's measures of bandwidth
// alone: stereo at 64 kbit/s graded -1.755, -1.438 and -1.293 at 11.0 to
// 18.9, 20.3 and 22.05 kHz, its measures of noise alike (TotalNMR within
// 0.02 dB), and stereo at 48 and mono at 32 gained 0.38 and 0.19 at 11.0
// to 22.05 kHz.
// The treble above about 19 kHz is not counted, as inaudible.
const SPANS: [Span; 3] = [
    Span::new(0.0, 5_900.0, 17_600.0),
    Span::new(28_000.0, 6_500.0, 18_900.0),
    Span::new(37_000.0, 7_000.0, 18_900.0),
];

/// [`SPANS`], where the core is not coded by perceptual noise substitution.
//
// Spec gap: as for [`SPANS`]. Without perceptual noise substitution, the
// core's lines left uncoded between its peaks make it, and the band that
// SBR patches from it, sparse, the more so the higher the crossover: stereo
// at 48 kbit/s graded 0.25 lower at 6.5 to 17.6 kHz than with it. Graded
// without it: stereo at 48 kbit/s best at 5.2 to 16.2 kHz, 0.06 above 6.5
// to 17.6 kHz; mono at 32 at 6.5 to 17.6 kHz, 0.16 above 5.2 to 16.2 kHz,
// which the row takes for both; stereo at 32 at 3.8 to 14.8 and 4.5 to
// 16.2 kHz, within 0.01, and mono at 24 at 4.5 to 16.2 kHz, both with the
// limiter on. At 64 kbit/s, which is coded so by default, stereo graded
// best at 7.2 to 18.9 kHz; at 48 kHz, at 6.75 to 18.4 kHz, 0.03 above 7.5
// kHz, and 0.01 below 6.4 kHz, which ended the treble lower (see [`SPANS`]).
// At 80 kbit/s, crossovers up to 11.0 kHz graded within 0.05 of each other.
const SPANS_WITHOUT_NOISE: [Span; 3] = [
    Span::new(0.0, 4_500.0, 16_200.0),
    Span::new(28_000.0, 6_500.0, 17_600.0),
    Span::new(37_000.0, 7_000.0, 18_900.0),
];

impl Span {
    const fn new(least_rate: f64, crossover_hz: f64, end_hz: f64) -> Self {
        Self {
            least_rate,
            crossover_hz,
            end_hz,
        }
    }
}

/// The band parameters, of `freq_scale` and otherwise the defaults of
/// `bs_header_extra_1`, whose tables at `fs_sbr` have the crossover and upper
/// end nearest `span`'s, by the sum of their distances; or none, where no
/// tables can be made.
//
// Spec gap: 4.B.18 leaves the frequency scale, `bs_freq_scale`, to the
// encoder. With four envelopes a frame, the default 2 graded 0.01 to 0.02
// higher than 3 in stereo at 48 kbit/s, at 44.1 and 48 kHz, and in mono at
// 32 (PEAQ, black box, 15 tracks of the tuning set); 3 lost 0.08 to 0.12 at
// stereo 32 and mono 24, and 1 graded within 0.02 of 2. At the lowest rates,
// 3 is taken (see [`has_few_bits`]).
fn bands_near(fs_sbr: u32, span: &Span, freq_scale: u8) -> Option<BandParameters> {
    let subband = f64::from(fs_sbr) / 128.0;
    let params = |start_freq, stop_freq| BandParameters {
        start_freq,
        stop_freq,
        freq_scale,
        alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
        xover_band: 0,
        noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
    };
    let tables: Vec<(BandParameters, BandTables)> = (0..16)
        .flat_map(|start| (0..16).map(move |stop| (start, stop)))
        .filter_map(|(start, stop)| {
            let bands = params(start, stop);
            Some((bands, BandTables::new(fs_sbr, bands).ok()?))
        })
        .collect();
    let distance = |t: &BandTables| {
        (t.kx() as f64 * subband - span.crossover_hz).abs()
            + (t.k2 as f64 * subband - span.end_hz).abs()
    };
    (tables.iter())
        .min_by(|(_, a), (_, b)| distance(a).total_cmp(&distance(b)))
        .map(|&(bands, _)| bands)
}

/// Encodes a stream of AAC-LC with SBR from PCM as it arrives, a frame for
/// each 2048 samples of each channel.
pub struct SbrStreamEncoder {
    core: StreamEncoder,
    header: Header,
    bands: BandTables,
    elements: Vec<ElementEncoder>,
    /// The parametric stereo of a pair of channels coded as the mono core's
    /// one, if any.
    ps: Option<PsEncoder>,
    /// The bits of fill element each element's payload may take in a
    /// frame (see [`Self::new`]).
    budgets: Vec<u32>,
    /// Each channel's samples not yet analyzed, fewer than
    /// [`SUBBAND_SAMPLES`].
    pending: Vec<Vec<f64>>,
    /// Each channel's samples at half the sampling frequency not yet given
    /// to the core.
    core_pending: Vec<Vec<f64>>,
    /// The frames whose SBR payloads are queued.
    queued: u64,
    /// About how many samples apart frames carry the headers whatever the
    /// frames before (see [`Self::with_independent_frames`]).
    independent_period: Option<NonZeroU32>,
    /// The last frame queued that carried the headers.
    last_header: u64,
    /// The samples each channel was given.
    samples: u64,
    /// The samples at half the sampling frequency given to the core.
    core_samples: u64,
    /// The most samples at half the sampling frequency, and subband
    /// samples of a channel, held at once.
    #[cfg(test)]
    held: (usize, usize),
}

impl SbrStreamEncoder {
    /// A stream of the AAC core `core`, at half the sampling frequency, and
    /// SBR with `header`; or why there can be none. The core is coded as
    /// that of SBR, whatever `core.sbr_core` says.
    ///
    /// Spec gap: 4.B.18 leaves the split of a frame's bits between the AAC
    /// core and SBR to the encoder. Each frame's SBR payloads are estimated
    /// first, and the core is coded in the bits they leave (see
    /// `StreamEncoder::encode_frame`). They take at most the bits that
    /// leave the core's shortest frame, of long windows and silent
    /// channels, within the bits the rate brings each frame
    /// ([`StreamConfig::max_sbr_bits`]), so that the core can be coded
    /// whatever its reservoir holds; shared by the elements in proportion
    /// to their channels, each share at most what one fill element holds
    /// ([`SbrFill::MAX_BITS`]). A payload of four envelopes that takes more
    /// than 0.45 of its element's share, or 0.6 where bits are few (see
    /// `has_few_bits`), is estimated again with one, and, over the share
    /// still, made flat, of bits that do not depend on the signal (see
    /// [`ElementEncoder::frame`]); a rate whose shares cannot carry the flat
    /// payloads with a header is refused.
    pub fn new(core: StreamConfig, header: Header) -> Result<Self, ConfigError> {
        Self::with_ps(core, header, None)
    }

    /// A stream of HE-AAC v2 (ISO/IEC 14496-3, Annex 8.A): a pair of
    /// channels coded as the mono AAC core `core` with SBR, as
    /// [`Self::new`] codes it, of their mono signal, and the parametric
    /// stereo of `config` with `envelopes` envelopes a frame, its PS header
    /// sent with each SBR header; or why there can be none.
    pub fn new_parametric_stereo(
        core: StreamConfig,
        header: Header,
        config: PsConfig,
        envelopes: usize,
    ) -> Result<Self, ConfigError> {
        Self::with_ps(core, header, Some((config, envelopes)))
    }

    /// Whether a stream of `core`, `header` and parametric stereo of
    /// `ps`, if given, can be coded, as [`Self::new`] and
    /// [`Self::new_parametric_stereo`] check it, without making it.
    pub fn check(
        core: StreamConfig,
        header: Header,
        ps: Option<(PsConfig, usize)>,
    ) -> Result<(), ConfigError> {
        Self::checked(core, header, ps).map(|_| ())
    }

    /// The core's configuration as SBR's, the band tables of `header` and
    /// each element's budget (see [`Self::new`]), if the stream can be
    /// coded.
    fn checked(
        core: StreamConfig,
        header: Header,
        ps: Option<(PsConfig, usize)>,
    ) -> Result<(StreamConfig, BandTables, Vec<u32>), ConfigError> {
        if ps.is_some_and(|(config, envelopes)| {
            core.channel_configuration != ChannelConfiguration::Mono
                || !config.is_baseline()
                || !matches!(envelopes, 1 | 2 | 4)
        }) {
            return Err(ConfigError::ParametricStereo);
        }
        let core = StreamConfig {
            sbr_core: true,
            ..core
        };
        if !core.is_valid() {
            return Err(ConfigError::Core);
        }
        let fs_sbr = 2 * core.sampling_frequency.hz();
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&fs_sbr) {
            return Err(ConfigError::SampleRate);
        }
        if !header.fits_its_fields() {
            return Err(ConfigError::Field);
        }
        let bands = BandTables::new(fs_sbr, header.bands).map_err(ConfigError::Bands)?;
        let kinds = core.channel_configuration.elements();
        // The shares, and the part of them that four envelopes may take,
        // bind at the lowest rates only: at 44.1 kHz, on 15 tracks of the
        // tuning set in stereo at 32 to 64 kbit/s and mono at 24, the
        // payloads took 122 to 221 bits a frame on average and 367 at most,
        // against shares of 1024 to 2167 bits, so that drawing on the
        // reservoir for them would change no payload.
        let max_sbr_bits = u64::from(core.max_sbr_bits());
        let sbr_channels: u64 = (kinds.iter())
            .filter(|&&kind| kind != ElementKind::Lfe)
            .map(|kind| kind.channels() as u64)
            .sum();
        let budgets: Vec<u32> = (kinds.iter())
            .map(|&kind| match kind {
                ElementKind::Lfe => 0,
                _ => ((max_sbr_bits * kind.channels() as u64 / sbr_channels) as u32)
                    .min(SbrFill::MAX_BITS),
            })
            .collect();
        if (kinds.iter().zip(&budgets)).any(|(&kind, &budget)| {
            ElementEncoder::flat_bits(kind, &header, &bands, ps.map(|(config, _)| config)) > budget
        }) {
            return Err(ConfigError::Bitrate);
        }
        Ok((core, bands, budgets))
    }

    fn with_ps(
        core: StreamConfig,
        header: Header,
        ps: Option<(PsConfig, usize)>,
    ) -> Result<Self, ConfigError> {
        let (core, bands, budgets) = Self::checked(core, header, ps)?;
        let kinds = core.channel_configuration.elements();
        let channels = core.channel_configuration.channels();
        let ps = ps.map(|(config, envelopes)| PsEncoder::new(config, envelopes));
        let grid_share = match has_few_bits(&core) {
            true => FEW_BITS_GRID_SHARE,
            false => GRID_SHARE,
        };
        // The core codes no line above kx's: the decoder replaces the
        // subbands from kx up, each of 32 lines of 1024 (4.6.18.5).
        let core = StreamEncoder::new(core).with_line_limit(32 * bands.kx());
        Ok(Self {
            core,
            header,
            bands,
            elements: kinds
                .iter()
                .map(|&kind| ElementEncoder::new(kind, grid_share))
                .collect(),
            budgets,
            pending: vec![
                Vec::with_capacity(SUBBAND_SAMPLES);
                if ps.is_some() { 2 } else { channels }
            ],
            ps,
            core_pending: vec![Vec::new(); channels],
            queued: 0,
            independent_period: None,
            last_header: 0,
            samples: 0,
            core_samples: 0,
            #[cfg(test)]
            held: (0, 0),
        })
    }

    /// Has the frame whose start is nearest each multiple of `samples` of
    /// the output, the later where two are as near, carry the SBR header,
    /// and the PS header, if any, as
    /// [`Config::independent_frames_every`](crate::Config::independent_frames_every)
    /// asks: frame `n` decodes to the output's samples from `2048 n`.
    pub fn with_independent_frames(mut self, samples: NonZeroU32) -> Self {
        self.independent_period = Some(samples);
        self
    }

    /// Whether every frame carries the headers: whether the period of
    /// [`Self::with_independent_frames`] is at most a frame's 2048 samples,
    /// as each frame's start is then within half a frame of a multiple.
    pub fn every_frame_carries_the_headers(&self) -> bool {
        self.independent_period
            .is_some_and(|p| p.get() <= 2 * FRAME_SAMPLES as u32)
    }

    /// Whether frame `n` carries the headers: the first, those
    /// [chosen](Self::with_independent_frames), and any [`HEADER_INTERVAL`]
    /// frames after the last that carried them.
    //
    // Spec gap: 14496-3 says only that "SBR extension data elements with an
    // SBR header part are typically sent twice per second" (4.5.2.8.2.1),
    // and leaves which frames carry it to the encoder. A frame chosen for a
    // decoder to start at carries it, and the count of HEADER_INTERVAL
    // frames to the next starts again from the last that carried it, so
    // that the count adds none right after a chosen frame, and none are
    // more than HEADER_INTERVAL frames apart; the count may still fall
    // right before a chosen frame. Without chosen frames, it is every
    // HEADER_INTERVAL frames from the first.
    fn sends_header(&self, n: u64) -> bool {
        independent::starts_independent(n, 2 * FRAME_SAMPLES as u32, self.independent_period)
            || n - self.last_header >= HEADER_INTERVAL
    }

    /// The `AudioSpecificConfig()` that describes the stream: of SBR, or of
    /// SBR and parametric stereo, signalled hierarchically, of the core (see
    /// [`audio_specific_config::hierarchical`]).
    pub fn audio_specific_config(&self) -> Vec<u8> {
        let config = self.core.config();
        audio_specific_config::hierarchical(
            config.sampling_frequency,
            config.channel_configuration,
            self.ps.is_some(),
        )
    }

    /// The bits of the decoder's input buffer of the core.
    pub fn decoder_buffer_bits(&self) -> u32 {
        self.core.decoder_buffer_bits()
    }

    /// Queues `bytes` for the core's data streams, of which it carries none:
    /// they are dropped at the end, as [`StreamEnd`] counts them.
    pub fn push_data_stream(&mut self, bytes: &[u8]) {
        self.core.push_data_stream(bytes);
    }

    /// The bytes queued for data streams.
    pub fn data_stream_pending(&self) -> usize {
        self.core.data_stream_pending()
    }

    /// The sampling frequency of the input and of the decoded output, in
    /// Hz: twice the core's, at most [`MAX_SAMPLE_RATE`], at which a
    /// decoder of the HE AAC profile gives its output.
    pub fn sample_rate(&self) -> u32 {
        2 * self.core.sample_rate()
    }

    /// Takes `channels`, the next samples of each channel at full scale
    /// 1.0, in the order of the elements that carry them, or the left and
    /// right channels of parametric stereo, and gives `out` the frames they
    /// complete.
    ///
    /// # Panics
    ///
    /// If there is not one slice for each channel, all of one length: a
    /// caller's error.
    pub fn encode<O: FrameSink + ?Sized>(&mut self, channels: &[&[f64]], out: &mut O) {
        assert_eq!(channels.len(), self.pending.len(), "one slice per channel");
        let len = channels[0].len();
        assert!(
            channels.iter().all(|c| c.len() == len),
            "every channel has the same number of samples"
        );
        let mut at = 0;
        while at < len {
            let take = (SUBBAND_SAMPLES - self.pending[0].len()).min(len - at);
            for (pending, channel) in self.pending.iter_mut().zip(channels) {
                pending.extend_from_slice(&channel[at..at + take]);
            }
            at += take;
            if self.pending[0].len() == SUBBAND_SAMPLES {
                self.analyze_pending();
                // A frame's samples at a time, so that what is held stays
                // bounded however long `channels` is.
                if self.core_pending[0].len() >= FRAME_SAMPLES {
                    self.queue_ready();
                    self.code(out);
                }
            }
        }
        self.samples += len as u64;
        self.queue_ready();
        self.code(out);
    }

    /// Analyzes the pending block of [`SUBBAND_SAMPLES`] of each channel.
    fn analyze_pending(&mut self) {
        if let Some(ps) = &mut self.ps {
            let block =
                |c: &Vec<f64>| -> [f64; 64] { c.as_slice().try_into().expect("64 samples") };
            let m = ps.push(&block(&self.pending[0]), &block(&self.pending[1]));
            self.elements[0].push_subbands(&[m], &self.bands, &mut self.core_pending[..1]);
        } else {
            let mut c = 0;
            for element in &mut self.elements {
                let n = element.kind().channels();
                let input: Vec<&[f64]> = self.pending[c..c + n].iter().map(Vec::as_slice).collect();
                element.push(&input, &self.bands, &mut self.core_pending[c..c + n]);
                c += n;
            }
        }
        for pending in &mut self.pending {
            pending.clear();
        }
        #[cfg(test)]
        {
            let history = self.elements.iter().map(ElementEncoder::held).max();
            self.held.0 = self.held.0.max(self.core_pending[0].len());
            self.held.1 = self.held.1.max(history.unwrap_or(0));
        }
    }

    /// Queues the SBR payloads of the frames that can be estimated.
    fn queue_ready(&mut self) {
        while self.elements.iter().all(|e| e.ready(self.queued))
            && self.ps.as_ref().is_none_or(|ps| ps.ready(self.queued))
        {
            let n = self.queued;
            let send = self.sends_header(n);
            if send {
                self.last_header = n;
            }
            let ps = self.ps.as_ref().map(|ps| ps.estimate(n, send));
            let mut sent = None;
            let payloads = (self.elements.iter_mut().zip(&self.budgets))
                .map(|(e, &budget)| {
                    let (fill, ps) =
                        e.frame(n, &self.header, &self.bands, send, budget, ps.as_ref())?;
                    sent = sent.take().or(ps);
                    Some(fill)
                })
                .collect();
            if let Some(ps) = &mut self.ps {
                ps.sent(n, sent.as_ref().expect("the ps_data() sent"));
            }
            self.core.push_sbr(payloads);
            self.queued += 1;
        }
    }

    /// Gives the core the samples at half the sampling frequency made.
    fn code<O: FrameSink + ?Sized>(&mut self, out: &mut O) {
        let channels: Vec<&[f64]> = self.core_pending.iter().map(Vec::as_slice).collect();
        let len = channels[0].len();
        if len == 0 {
            return;
        }
        // Each frame's SBR payloads are queued before the core codes it:
        // the core codes frame n once it has the core samples of block n +
        // 1, from the subband samples up to 32 * (n + 2) - 1, past the
        // last that frame n's payloads are estimated from.
        self.core.encode(&channels, out);
        self.core_samples += len as u64;
        for pending in &mut self.core_pending {
            pending.clear();
        }
    }

    /// Ends the stream: pads the input with silence, so that the decoded
    /// output holds all of it, [`DELAY`] samples late, and at least
    /// [`DECODER_DELAY`] samples more past it, and gives `out` the frames
    /// left. The end gives the samples each channel was given at the SBR
    /// tool's sampling frequency, before the padding.
    pub fn finish<O: FrameSink + ?Sized>(mut self, out: &mut O) -> StreamEnd {
        // Spec reading: a decoder whose SBR delays its output "shall
        // insure that this additional time delay", DECODER_DELAY in
        // dual-rate mode, "is taken into account when presenting the
        // composition unit" (ISO/IEC 14496-3, clause 1.6.7.2, Table 1.34):
        // it presents each frame's output from that many samples into it,
        // and so the input's last sample only from a frame that decodes
        // that many samples past it. The stream ends at least that far
        // past the decoded input, so that such a decoder, as well as one
        // that presents every sample from the first, gets all of the input.
        // Settled by decoding with ffmpeg and FAAD2 (black box): FAAD2
        // 2.11.4 takes the 962 samples out of its output of an MP4 file:
        // of a stream that ended less than 962 samples past the input, it
        // presented as many samples fewer than the input as the stream
        // fell short by, and none where the edit started within 962
        // samples of the stream's end; ffmpeg n9.1 presented none of a
        // file whose edit started in its last frame and lasted no more
        // samples than it started into it. Ended so, both present every
        // sample of the input, whatever its length; the conformance test
        // is `ffmpeg_and_faad_decode_short_he_aac_mp4_files_to_their_length`.
        let frames =
            (self.samples + (DELAY + DECODER_DELAY) as u64).div_ceil(2 * FRAME_SAMPLES as u64);
        // The core codes ceil((core samples + its DELAY) / 1024) frames:
        // give it silence for those frames, the last sample of the input
        // reaching it through the downsampler among them.
        let core_needed = (frames - 1) * FRAME_SAMPLES as u64;
        while self.core_samples + (self.core_pending[0].len() as u64) < core_needed
            || !self.pending[0].is_empty()
        {
            let zeros = vec![0.0; SUBBAND_SAMPLES - self.pending[0].len()];
            for pending in &mut self.pending {
                pending.extend_from_slice(&zeros);
            }
            self.analyze_pending();
        }
        let core_total = self.core_samples + self.core_pending[0].len() as u64;
        let core_frames = (core_total + crate::DELAY as u64).div_ceil(FRAME_SAMPLES as u64);
        debug_assert!(core_frames >= frames);
        // The SBR payloads of every frame the core codes, from silence past
        // what the core is given.
        while self.queued < core_frames {
            self.queue_ready();
            if self.queued < core_frames {
                match &mut self.ps {
                    Some(ps) => {
                        let m = ps.push(&[0.0; 64], &[0.0; 64]);
                        self.elements[0].push_subbands_only(&[m]);
                    }
                    None => {
                        for element in &mut self.elements {
                            element.push_silence();
                        }
                    }
                }
            }
        }
        self.code(out);
        StreamEnd {
            samples: self.samples,
            ..self.core.finish(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use super::*;
    use crate::channel_configuration::ChannelConfiguration;
    use crate::config::Framing;
    use crate::noiseless::decoder::IcsInfo;
    use crate::ps::bitstream::PsData;
    use crate::rate::Control;
    use crate::raw_data_block::decoder::{adts_frame, raw_data_block};
    use crate::sampling_frequency::SamplingFrequency;
    use crate::sbr::bitstream::{ChannelData, ElementData, Grid};
    use crate::sbr::decoder::{extension_payload, extension_payload_with_ps, values};
    use crate::sbr::envelope::time_reference;
    use crate::sbr::frequency::BandParameters;
    use crate::scalefactor_bands::Transform;

    fn header() -> Header {
        Header::new(
            BandParameters {
                start_freq: 5,
                stop_freq: 9,
                freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
                alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
                xover_band: 0,
                noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
            },
            false,
        )
    }

    fn noise(len: usize, seed: u32) -> Vec<f64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9) ^ 0x1234_5678;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f64::from(state) / f64::from(u32::MAX) * 2.0 - 1.0
            })
            .collect()
    }

    /// Steady tones far apart in SBR's range at 44.1 kHz: as one channel of
    /// a pair with [`signal`]'s bursts, dear to couple.
    fn tones_apart(len: usize) -> Vec<f64> {
        (0..len)
            .map(|t| {
                (0..5)
                    .map(|i| TAU * (6500.0 + 2500.0 * i as f64) / 44_100.0 * t as f64)
                    .map(|phase| 0.1 * phase.sin())
                    .sum()
            })
            .collect()
    }

    /// Tones, steady noise, bursts of noise of differing lengths and a
    /// rising noise.
    fn signal(len: usize, seed: u32, shift: usize) -> Vec<f64> {
        let white = noise(len, seed);
        (0..len)
            .map(|t| {
                let burst = match ((t + shift) / 3000) % 5 {
                    1 => 0.3,
                    3 if (t + shift) % 3000 < 400 => 0.5,
                    4 => 0.4 * ((t + shift) % 3000) as f64 / 3000.0,
                    _ => 0.0,
                };
                0.2 * (TAU * 440.0 * t as f64 / 44_100.0).sin() + (0.02 + burst) * white[t]
            })
            .collect()
    }

    /// The core's configuration of `channels` channels at 22.05 kHz.
    fn config(channels: usize, bits_per_second: u32, control: Control) -> StreamConfig {
        StreamConfig {
            sampling_frequency: SamplingFrequency::Hz22050,
            channel_configuration: match channels {
                1 => ChannelConfiguration::Mono,
                _ => ChannelConfiguration::Stereo,
            },
            bits_per_second,
            control,
            framing: Framing::Adts,
            flags: Default::default(),
            crc_protected: false,
            noise_substitution: false,
            sbr_core: false,
        }
    }

    /// The frames of `channels` given in pieces of `piece` samples, and
    /// the stream's end.
    fn encode_with(
        channels: &[Vec<f64>],
        config: StreamConfig,
        header: Header,
        piece: usize,
    ) -> (Vec<Vec<u8>>, StreamEnd) {
        let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
        let mut frames = Vec::new();
        let mut sink = |frame: &[u8]| frames.push(frame.to_vec());
        let channels: Vec<&[f64]> = channels.iter().map(Vec::as_slice).collect();
        let len = channels[0].len();
        for start in (0..len).step_by(piece.max(1)) {
            let piece: Vec<&[f64]> = channels
                .iter()
                .map(|c| &c[start..(start + piece).min(len)])
                .collect();
            encoder.encode(&piece, &mut sink);
        }
        let end = encoder.finish(&mut sink);
        assert_eq!(end.frames as usize, frames.len());
        assert_eq!(end.samples as usize, len);
        // The decoded output holds the input, DELAY samples late.
        assert!(2 * FRAME_SAMPLES * frames.len() >= len + DELAY);
        (frames, end)
    }

    fn encode(channels: &[Vec<f64>], bits_per_second: u32) -> (Vec<Vec<u8>>, BandTables) {
        let config = config(channels.len(), bits_per_second, Control::Constant);
        let bands = BandTables::new(44_100, header().bands).unwrap();
        // In pieces of a length that divides no block.
        let (frames, _) = encode_with(channels, config, header(), 1001);
        (frames, bands)
    }

    /// Reads every frame's SBR payloads, checking that they fill their
    /// fill elements, and gives them.
    fn payloads(
        frames: &[Vec<u8>],
        pair: bool,
        header: Header,
        core: SamplingFrequency,
    ) -> Vec<ElementData> {
        (frames.iter())
            .map(|frame| {
                let block = raw_data_block(adts_frame(frame).raw_data_block, core);
                let fill = &block.fills[0];
                let (read, _, _) = extension_payload(
                    &fill.payload,
                    fill.payload.len(),
                    pair,
                    2 * core.hz(),
                    Some(&header),
                );
                read.data
            })
            .collect()
    }

    /// The stream is the same however the input is cut, in pieces of a
    /// sample, of a length that divides no block, of more than a frame, or
    /// whole.
    #[test]
    fn the_stream_does_not_depend_on_how_the_input_is_cut() {
        let len = 30_000;
        let channels = vec![signal(len, 3, 0), signal(len, 4, 5000)];
        let config = config(2, 48_000, Control::Constant);
        let (whole, _) = encode_with(&channels, config, header(), len);
        for piece in [1, 1001, 5000] {
            let (frames, _) = encode_with(&channels, config, header(), piece);
            assert!(frames == whole, "in pieces of {piece}");
        }
    }

    /// A long input given at once is coded a frame at a time: what is held
    /// stays within a frame or two, as it does in pieces.
    #[test]
    fn a_long_input_is_held_a_frame_at_a_time() {
        let len = 44_100 * 10;
        let input = signal(len, 13, 0);
        let mut encoder =
            SbrStreamEncoder::new(config(1, 24_000, Control::Constant), header()).unwrap();
        let mut frames = 0;
        encoder.encode(&[&input], &mut |_: &[u8]| frames += 1);
        assert!(frames > 200);
        let (core, history) = encoder.held;
        assert!(core <= 2 * FRAME_SAMPLES, "{core} samples for the core");
        assert!(
            history <= 2 * super::super::encoder::FRAME_SUBBAND_SAMPLES,
            "{history} subband samples"
        );
    }

    /// The end counts the samples each channel was given at the SBR tool's
    /// sampling frequency, not the core's, nor the padding: for no input,
    /// an odd number of samples, and whole frames of the output, which end
    /// at least the decoder's delay past the input's end, and less than a
    /// frame more.
    #[test]
    fn the_end_counts_the_samples_given() {
        let longest = 2 * FRAME_SAMPLES * 3;
        for len in [
            0,
            1,
            509,
            510,
            4096,
            4097,
            longest - DELAY - DECODER_DELAY,
            longest,
        ] {
            let channels = vec![noise(len, 9)];
            let (frames, end) = encode_with(
                &channels,
                config(1, 24_000, Control::Constant),
                header(),
                777,
            );
            assert_eq!(end.samples, len as u64);
            let padding = 2 * FRAME_SAMPLES * frames.len() - DELAY - len;
            assert!(
                (DECODER_DELAY..DECODER_DELAY + 2 * FRAME_SAMPLES).contains(&padding),
                "{len} samples: {padding}"
            );
        }
    }

    /// Sampling frequencies of SBR beyond 16 to 48 kHz, header fields
    /// beyond their bits and cores that cannot be written are refused.
    #[test]
    fn configurations_are_checked() {
        let at = |fs| StreamConfig {
            sampling_frequency: fs,
            ..config(1, 24_000, Control::Constant)
        };
        for fs in [
            SamplingFrequency::Hz32000,
            SamplingFrequency::Hz44100,
            SamplingFrequency::Hz48000,
        ] {
            assert_eq!(
                SbrStreamEncoder::new(at(fs), header()).err(),
                Some(ConfigError::SampleRate)
            );
        }
        let crossover = Header::new(
            BandParameters {
                xover_band: 8,
                ..header().bands
            },
            false,
        );
        let limiter = Header {
            limiter_gains: 4,
            ..header()
        };
        for header in [crossover, limiter] {
            assert_eq!(
                SbrStreamEncoder::new(at(SamplingFrequency::Hz22050), header).err(),
                Some(ConfigError::Field)
            );
        }
        assert_eq!(
            SbrStreamEncoder::new(config(1, 100, Control::Constant), header()).err(),
            Some(ConfigError::Core)
        );
    }

    /// At 44.1 and 48 kHz, the default header gives the spans graded best
    /// at the rates graded, with perceptual noise substitution and without,
    /// and turns the limiter off; and wider bands below 16 kbit/s.
    #[test]
    fn the_default_header_gives_the_spans_graded() {
        let scale = |channels, bits_per_second| {
            let config = config(channels, bits_per_second, Control::Constant);
            default_header(&config).unwrap().bands.freq_scale
        };
        for channels in [1, 2] {
            assert_eq!(scale(channels, 15_999), 3);
            assert_eq!(scale(channels, 16_000), 2);
        }
        let span = |core_fs, channels, bits_per_second, noise_substitution| {
            let config = StreamConfig {
                sampling_frequency: core_fs,
                noise_substitution,
                ..config(channels, bits_per_second, Control::Constant)
            };
            let header = default_header(&config).unwrap();
            assert_eq!(header.limiter_gains, 3);
            let tables = BandTables::new(2 * core_fs.hz(), header.bands).unwrap();
            assert_eq!(header.bands.freq_scale, 2);
            (tables.kx(), tables.k2)
        };
        let fs = SamplingFrequency::Hz22050;
        assert_eq!(span(fs, 2, 32_000, true), (17, 51));
        assert_eq!(span(fs, 1, 24_000, true), (17, 51));
        assert_eq!(span(fs, 2, 48_000, true), (21, 55));
        assert_eq!(span(fs, 1, 32_000, true), (21, 55));
        assert_eq!(span(fs, 2, 56_000, true), (21, 55));
        assert_eq!(span(fs, 2, 64_000, true), (21, 55));
        assert_eq!(span(fs, 2, 32_000, false), (13, 47));
        assert_eq!(span(fs, 2, 48_000, false), (19, 51));
        assert_eq!(span(fs, 1, 32_000, false), (19, 51));
        assert_eq!(span(fs, 2, 64_000, false), (21, 55));
        let fs = SamplingFrequency::Hz24000;
        assert_eq!(span(fs, 2, 32_000, true), (16, 48));
        assert_eq!(span(fs, 1, 24_000, true), (16, 48));
        assert_eq!(span(fs, 2, 48_000, true), (17, 49));
        assert_eq!(span(fs, 1, 32_000, true), (17, 49));
        assert_eq!(span(fs, 2, 64_000, true), (18, 49));
        assert_eq!(span(fs, 2, 64_000, false), (18, 49));
        // The border between the rows, at 37 kbit/s a channel.
        assert_eq!(span(fs, 2, 55_400, true), (17, 49));
        assert_eq!(span(fs, 2, 55_500, true), (18, 49));
    }

    /// There is a default header for a core at half a sampling frequency of
    /// SBR, and none for one at another: an encoder would refuse it.
    #[test]
    fn the_default_header_is_given_at_the_sampling_frequencies_of_sbr() {
        for fs in [
            8000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 64_000, 88_200,
            96_000,
        ] {
            let config = StreamConfig {
                sampling_frequency: SamplingFrequency::from_hz(fs).unwrap(),
                ..config(2, 32_000, Control::Constant)
            };
            let sbr = (MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&(2 * fs));
            assert_eq!(default_header(&config).is_some(), sbr, "{fs} Hz");
            if !sbr {
                assert_eq!(
                    SbrStreamEncoder::new(config, header()).err(),
                    Some(ConfigError::SampleRate),
                    "{fs} Hz"
                );
            }
        }
    }

    /// At each sampling frequency of SBR, in mono and stereo, with
    /// perceptual noise substitution and without, the default header makes
    /// an encoder at each rate of the core from 8 kbit/s for each channel.
    #[test]
    fn the_default_header_is_accepted() {
        for fs in [8000, 11_025, 12_000, 16_000, 22_050, 24_000] {
            for channels in [1, 2] {
                for noise_substitution in [false, true] {
                    for bits_per_second in (8_000 * channels as u32..400_000).step_by(1000) {
                        let config = StreamConfig {
                            sampling_frequency: SamplingFrequency::from_hz(fs).unwrap(),
                            noise_substitution,
                            ..config(channels, bits_per_second, Control::Constant)
                        };
                        if !config.is_valid() {
                            continue;
                        }
                        let header = default_header(&config).unwrap();
                        assert!(SbrStreamEncoder::new(config, header).is_ok(), "{config:?}");
                    }
                }
            }
        }
    }

    /// At the lowest rate accepted, the stream is coded whatever the
    /// signal, its payloads falling back to one envelope and to flat
    /// values; a rate a bit per second lower is refused for its SBR. The
    /// lowest rate of the core alone (1895 bit/s in mono) is.
    #[test]
    fn the_lowest_rate_accepted_codes_every_frame() {
        let core_min = config(1, 0, Control::Constant).min_bits_per_second();
        assert_eq!(
            SbrStreamEncoder::new(config(1, core_min, Control::Constant), header()).err(),
            Some(ConfigError::Bitrate)
        );
        let len = 44_100;
        for channels in [
            vec![signal(len, 5, 0)],
            vec![signal(len, 5, 0), signal(len, 6, 7000)],
        ] {
            let n = channels.len();
            let min = (1..200_000)
                .find(|&bits| {
                    SbrStreamEncoder::new(config(n, bits, Control::Constant), header()).is_ok()
                })
                .unwrap();
            assert!(min > config(n, 0, Control::Constant).min_bits_per_second());
            assert_eq!(
                SbrStreamEncoder::new(config(n, min - 1, Control::Constant), header()).err(),
                Some(ConfigError::Bitrate)
            );
            for control in [
                Control::Constant,
                Control::Mean,
                Control::Variable {
                    noise_offset_db: 0.0,
                },
            ] {
                let (frames, _) = encode_with(&channels, config(n, min, control), header(), 4096);
                let data = payloads(&frames, n == 2, header(), SamplingFrequency::Hz22050);
                let one = |g: &Grid| g.envelopes() == 1 && !g.freq_res(0);
                assert!(
                    data.iter().any(|d| match d {
                        ElementData::Single(g, _) | ElementData::Coupled(g, _) => one(g),
                        ElementData::Independent(g, _) => g.iter().all(one),
                    }),
                    "{n} channels, {control:?}: no payload fell back"
                );
                // Flat: coded in frequency, every difference 0.
                let flat = |c: &ChannelData| {
                    !c.df_env.iter().chain(&c.df_noise).any(|&df| df)
                        && (c.envelopes.iter().chain(&c.noise))
                            .all(|v| v[1..].iter().all(|&d| d == 0))
                };
                assert!(
                    data.iter().any(|d| match d {
                        ElementData::Single(g, c) => one(g) && flat(c),
                        ElementData::Coupled(g, c) => one(g) && c.iter().all(flat),
                        ElementData::Independent(g, c) => g.iter().all(one) && c.iter().all(flat),
                    }),
                    "{n} channels, {control:?}: no payload made flat"
                );
            }
        }
    }

    /// At the lowest rate accepted with parametric stereo, in each
    /// baseline configuration with 1, 2 and 4 envelopes, every frame with
    /// an SBR header carries a PS header and envelopes coded in frequency,
    /// so that a decoder may start with it (8.6.6.2), some made flat; every
    /// `ps_data()` reads with the PS header before it; a rate a bit per
    /// second lower is refused.
    #[test]
    fn the_lowest_rate_accepted_with_parametric_stereo_sends_its_headers() {
        let len = 44_100;
        let input = [signal(len, 5, 0), signal(len, 6, 7000)];
        let flat_payload = |data: &ElementData| match data {
            ElementData::Single(g, c) => {
                g.envelopes() == 1
                    && !g.freq_res(0)
                    && !c.df_env.iter().chain(&c.df_noise).any(|&df| df)
                    && (c.envelopes.iter().chain(&c.noise)).all(|v| v[1..].iter().all(|&d| d == 0))
            }
            _ => unreachable!("a single channel element"),
        };
        for (iid_mode, icc_mode) in [(0, 0), (1, 0), (1, 1), (3, 0), (4, 1)] {
            let ps = PsConfig { iid_mode, icc_mode };
            for envelopes in [1, 2, 4] {
                let new = |bits| {
                    SbrStreamEncoder::new_parametric_stereo(
                        config(1, bits, Control::Constant),
                        header(),
                        ps,
                        envelopes,
                    )
                };
                let rates: Vec<u32> = (1..200_000).collect();
                let min = rates[rates.partition_point(|&bits| new(bits).is_err())];
                assert_eq!(new(min - 1).err(), Some(ConfigError::Bitrate));
                let mut encoder = new(min).unwrap();
                let mut frames = Vec::new();
                let mut sink = |frame: &[u8]| frames.push(frame.to_vec());
                encoder.encode(&[&input[0], &input[1]], &mut sink);
                encoder.finish(&mut sink);
                let (mut sbr_header, mut ps_config, mut flat_headers) = (None, None, 0);
                for (n, frame) in frames.iter().enumerate() {
                    let what = format!("{ps:?}, {envelopes} envelopes, frame {n}");
                    let block = raw_data_block(
                        adts_frame(frame).raw_data_block,
                        SamplingFrequency::Hz22050,
                    );
                    let fill = &block.fills[0];
                    let (read, current, _) = extension_payload_with_ps(
                        &fill.payload,
                        fill.payload.len(),
                        false,
                        44_100,
                        sbr_header.as_ref(),
                        ps_config,
                    );
                    sbr_header = Some(current);
                    let data = read.ps.expect("a ps_data()");
                    ps_config = Some(data.config);
                    if read.header.is_some() {
                        assert!(data.header, "{what}: no PS header");
                        assert!(!data.iid.is_empty(), "{what}: no envelope");
                        assert!(
                            data.iid.iter().chain(&data.icc).all(|e| !e.dt),
                            "{what}: coded in time"
                        );
                        if flat_payload(&read.data) {
                            assert_eq!(data, PsData::flat_header(ps), "{what}");
                            flat_headers += 1;
                        }
                    }
                }
                assert!(flat_headers > 0, "{ps:?}, {envelopes} envelopes: none flat");
            }
        }
    }

    /// A pair whose high bands are tones in every other band of low
    /// resolution, of two subbands, the bands moved each quarter of a frame,
    /// louder in each channel by turns, asks for payloads of four envelopes
    /// of 24 bands per channel. At 32 kHz, at the lowest rate accepted, some
    /// take more than the share for SBR, and fall back to fewer bits, and
    /// every frame is coded.
    #[test]
    fn a_payload_over_its_share_falls_back() {
        let header = Header::new(
            BandParameters {
                start_freq: 4,
                stop_freq: 13,
                freq_scale: 0,
                alter_scale: false,
                xover_band: 0,
                noise_bands: 2,
            },
            false,
        );
        let at = |bits_per_second| StreamConfig {
            sampling_frequency: SamplingFrequency::Hz16000,
            ..config(2, bits_per_second, Control::Constant)
        };
        let bands = BandTables::new(32_000, header.bands).unwrap();
        assert_eq!((bands.kx(), bands.n_high()), (16, 48));
        let len = 12 * 2 * FRAME_SAMPLES;
        let quarter = FRAME_SAMPLES / 2;
        // Quarters that line up with the frames', and a raised cosine of
        // 128 samples from one to the next.
        let (shift, fade) = (384, 128);
        // The tones of channel c in quarter h, with Schroeder's phases.
        let tones = |c: usize, h: usize, t: usize| -> f64 {
            (16..64)
                .filter(|k| (k / 2 / c + h) % 2 == 0)
                .map(|k| {
                    let phase = PI * (k * k) as f64 / 64.0;
                    (TAU * (k as f64 + 0.5) * t as f64 / 128.0 + phase).cos()
                })
                .sum()
        };
        let channel = |c: usize, gains: [f64; 2]| -> Vec<f64> {
            let in_quarter = |h: usize, t: usize| gains[h % 2] * tones(c, h, t);
            let x: Vec<f64> = (0..len)
                .map(|t| {
                    let (h, into) = ((t + shift) / quarter, (t + shift) % quarter);
                    if h == 0 || into >= fade {
                        return in_quarter(h, t);
                    }
                    let w = 0.5 - 0.5 * (PI * into as f64 / fade as f64).cos();
                    w * in_quarter(h, t) + (1.0 - w) * in_quarter(h - 1, t)
                })
                .collect();
            let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            x.iter().map(|v| 0.99 * v / peak).collect()
        };
        let channels = vec![channel(1, [0.55, 1.0]), channel(2, [1.0, 0.55])];
        let min = (1..200_000)
            .find(|&bits| SbrStreamEncoder::new(at(bits), header).is_ok())
            .unwrap();
        let (frames, _) = encode_with(&channels, at(min), header, 4096);
        let data = payloads(&frames, true, header, SamplingFrequency::Hz16000);
        // One envelope: what no frame is first given.
        let one = |g: &Grid| g.envelopes() == 1 && !g.freq_res(0);
        assert!(
            data.iter().any(|d| match d {
                ElementData::Single(g, _) | ElementData::Coupled(g, _) => one(g),
                ElementData::Independent(g, _) => g.iter().all(one),
            }),
            "{min} bit/s: no payload fell back"
        );
    }

    /// Under a header of 3.0 dB steps, a pair is coded with grids that agree
    /// on setting `bs_amp_res` to 0, and with 3.0 dB steps.
    #[test]
    fn a_pair_is_coded_with_unambiguous_amp_res() {
        let len = 44_100 * 2;
        let steady = tones_apart(len);
        let bursts = signal(len, 12, 0);
        let header = Header {
            amp_res: true,
            ..header()
        };
        let (frames, _) = encode_with(
            &[steady, bursts],
            config(2, 64_000, Control::Constant),
            header,
            4096,
        );
        let data = payloads(&frames, true, header, SamplingFrequency::Hz22050);
        assert!(data.iter().all(|d| d.amp_res_is_unambiguous(true)));
        assert!(data.iter().any(|d| d.amp_res(true)), "no 3.0 dB steps");
        assert!(
            (data.iter()).any(|d| matches!(d, ElementData::Independent(..))),
            "no pair coded without coupling"
        );
    }

    /// What a decoder holds of a channel from the frame before: its last
    /// envelope's values and resolution, and its last noise floor's.
    #[derive(Default, Clone)]
    struct Held {
        envelope: Option<(Vec<i32>, bool)>,
        noise: Option<Vec<i32>>,
    }

    /// Every frame's element is followed by a fill element of its SBR
    /// payload, which fills its bytes, with a header every
    /// HEADER_INTERVAL frames; the values decoded from it, in time across
    /// frames too, are within the ranges of 4.6.18.3.6; and the core codes
    /// no line from kx's up.
    #[test]
    fn every_frame_carries_a_valid_payload() {
        let len = 44_100 * 2;
        // A pair that is dear to couple in part of it.
        let second: Vec<f64> = (signal(len, 2, 0).into_iter().zip(tones_apart(len)))
            .enumerate()
            .map(|(t, (x, tones))| if t < len / 2 { x } else { tones })
            .collect();
        for channels in [vec![signal(len, 1, 0)], vec![signal(len, 1, 0), second]] {
            let pair = channels.len() == 2;
            let (frames, bands) = encode(&channels, if pair { 48_000 } else { 24_000 });
            let mut held = vec![Held::default(); channels.len()];
            let mut grids = std::collections::BTreeSet::new();
            // Whether frames were coded without coupling, and with it.
            let mut coupled = [false, false];
            let mut max_cnt = 0;
            for (n, frame) in frames.iter().enumerate() {
                let adts = adts_frame(frame);
                let block = raw_data_block(adts.raw_data_block, SamplingFrequency::Hz22050);
                // The SBR payload's fill element right after the element,
                // and any others fill data.
                let fill = &block.fills[0];
                assert_eq!(fill.after, 1, "frame {n}: the fill follows the element");
                for other in &block.fills[1..] {
                    assert!(other.payload.first().is_none_or(|b| b >> 4 == 0b0001));
                }
                max_cnt = max_cnt.max(fill.payload.len());
                // The core's lines from 32 kx up are zero in long windows.
                for ics in &block.elements[0].element.channels {
                    let info: &IcsInfo = &ics.info;
                    if info.transform() == Transform::Long {
                        let above: Vec<(usize, i32)> = ics.lines[0]
                            .iter()
                            .copied()
                            .enumerate()
                            .skip(32 * bands.kx())
                            .filter(|&(_, q)| q != 0)
                            .collect();
                        assert!(
                            above.is_empty(),
                            "frame {n}: {above:?} tns {:?} pulses {:?} len {}",
                            ics.tns.is_some(),
                            ics.pulses.is_some(),
                            ics.lines[0].len()
                        );
                    }
                }
                let (read, current, _) = extension_payload(
                    &fill.payload,
                    fill.payload.len(),
                    pair,
                    44_100,
                    Some(&header()),
                );
                assert_eq!(
                    read.header.is_some(),
                    n as u64 % HEADER_INTERVAL == 0,
                    "frame {n}"
                );
                assert_eq!(current, header());
                if read.header.is_some() {
                    held = vec![Held::default(); channels.len()];
                }
                let (grids_of, data, balance): (Vec<_>, Vec<_>, [bool; 2]) = match &read.data {
                    ElementData::Single(g, c) => (vec![g.clone()], vec![c.clone()], [false; 2]),
                    ElementData::Coupled(g, [c0, c1]) => {
                        coupled[1] = true;
                        (
                            vec![g.clone(), g.clone()],
                            vec![c0.clone(), c1.clone()],
                            [false, true],
                        )
                    }
                    ElementData::Independent([g0, g1], [c0, c1]) => {
                        coupled[0] = true;
                        (
                            vec![g0.clone(), g1.clone()],
                            vec![c0.clone(), c1.clone()],
                            [false; 2],
                        )
                    }
                };
                for (ch, (grid, c)) in grids_of.iter().zip(&data).enumerate() {
                    grids.insert((grid.envelopes(), grid.freq_res(0)));
                    let delta = if balance[ch] { 2 } else { 1 };
                    let previous = (held[ch].envelope.clone())
                        .map(|(v, high)| time_reference(&v, high, grid.freq_res(0), &bands));
                    let env = values(&c.envelopes, &c.df_env, delta, previous, |p, l| {
                        time_reference(p, grid.freq_res(l - 1), grid.freq_res(l), &bands)
                    });
                    let noise = values(
                        &c.noise,
                        &c.df_noise,
                        delta,
                        held[ch].noise.clone(),
                        |p, _| p.to_vec(),
                    );
                    // One noise floor a frame, sent for both halves.
                    assert!(noise.windows(2).all(|q| q[0] == q[1]), "frame {n}");
                    // Only silence, as before and after the input, is one
                    // envelope, at the least level.
                    if grid.envelopes() == 1 {
                        assert!(balance[ch] || env[0].iter().all(|&e| e == 0), "frame {n}");
                    }
                    for e in env.iter().flatten() {
                        if balance[ch] {
                            assert!(e % 2 == 0 && (0..=48).contains(e), "frame {n}: {e}");
                        } else {
                            assert!((0..=127).contains(e), "frame {n}: {e}");
                        }
                    }
                    for q in noise.iter().flatten() {
                        if balance[ch] {
                            assert!(q % 2 == 0 && (0..=24).contains(q), "frame {n}: {q}");
                        } else {
                            assert!((0..=30).contains(q), "frame {n}: {q}");
                        }
                    }
                    let last = grid.envelopes() - 1;
                    held[ch].envelope = Some((env[last].clone(), grid.freq_res(last)));
                    held[ch].noise = noise.last().cloned();
                }
            }
            assert_eq!(
                grids.into_iter().collect::<Vec<_>>(),
                [(1, false), (4, false)],
                "envelopes"
            );
            // Payloads long enough for esc_count.
            if pair {
                assert!(max_cnt >= 15, "{max_cnt}");
                assert_eq!(coupled, [true, true], "independent and coupled frames");
            }
        }
    }

    /// The frames of `channels` coded as the core `config` with SBR, and
    /// parametric stereo of `ps`, if given, with the headers sent about
    /// every `period` samples, if given.
    fn encode_independent(
        channels: &[Vec<f64>],
        config: StreamConfig,
        ps: Option<(PsConfig, usize)>,
        period: Option<u32>,
    ) -> Vec<Vec<u8>> {
        let mut encoder = match ps {
            None => SbrStreamEncoder::new(config, header()),
            Some((ps, envelopes)) => {
                SbrStreamEncoder::new_parametric_stereo(config, header(), ps, envelopes)
            }
        }
        .unwrap();
        if let Some(period) = period {
            encoder = encoder.with_independent_frames(NonZeroU32::new(period).unwrap());
        }
        let mut frames = Vec::new();
        let mut sink = |frame: &[u8]| frames.push(frame.to_vec());
        let channels: Vec<&[f64]> = channels.iter().map(Vec::as_slice).collect();
        for start in (0..channels[0].len()).step_by(1001) {
            let piece: Vec<&[f64]> = (channels.iter())
                .map(|c| &c[start..(start + 1001).min(c.len())])
                .collect();
            encoder.encode(&piece, &mut sink);
        }
        encoder.finish(&mut sink);
        frames
    }

    /// Each frame's SBR payload, read with the headers before it, and
    /// whether it codes anything in time: an envelope or noise floor of
    /// SBR, or IID or ICC of parametric stereo.
    fn read_independent(frames: &[Vec<u8>], pair: bool) -> Vec<(ExtensionDataRead, bool)> {
        let (mut sbr_header, mut ps_config) = (None, None);
        (frames.iter())
            .map(|frame| {
                let block =
                    raw_data_block(adts_frame(frame).raw_data_block, SamplingFrequency::Hz22050);
                let fill = &block.fills[0];
                let (read, current, _) = extension_payload_with_ps(
                    &fill.payload,
                    fill.payload.len(),
                    pair,
                    44_100,
                    sbr_header.as_ref(),
                    ps_config,
                );
                sbr_header = Some(current);
                if let Some(ps) = &read.ps {
                    ps_config = Some(ps.config);
                }
                let channels: Vec<&ChannelData> = match &read.data {
                    ElementData::Single(_, c) => vec![c],
                    ElementData::Coupled(_, c) | ElementData::Independent(_, c) => {
                        c.iter().collect()
                    }
                };
                // The first envelope and noise floor, and the first IID
                // and ICC: those after them in the frame may be coded in
                // time from them.
                let in_time = (channels.iter())
                    .any(|c| c.df_env.first() == Some(&true) || c.df_noise.first() == Some(&true))
                    || (read.ps.iter()).any(|ps| {
                        ps.iid.first().is_some_and(|e| e.dt) || ps.icc.first().is_some_and(|e| e.dt)
                    });
                let read = ExtensionDataRead {
                    sbr_header: read.header.is_some(),
                    ps_header: read.ps.as_ref().map(|ps| ps.header),
                };
                (read, in_time)
            })
            .collect()
    }

    /// What [`read_independent`] keeps of a payload's headers.
    #[derive(Debug)]
    struct ExtensionDataRead {
        sbr_header: bool,
        /// Whether a `ps_data()` carries a PS header, if there is one.
        ps_header: Option<bool>,
    }

    /// The frames chosen, the first and that nearest each multiple of the
    /// period, the later at a tie, in frames of 2048 samples.
    fn chosen(period: u32, frames: usize) -> Vec<usize> {
        (0..frames)
            .filter(|&j| independent::starts_independent(j as u64, 2048, NonZeroU32::new(period)))
            .collect()
    }

    /// With a period, in mono, stereo and with parametric stereo, each
    /// frame chosen, at ties too, carries the SBR header, and the PS header
    /// where there is parametric stereo, and codes nothing in time from the
    /// frames before; the count to the next header starts again from each
    /// header, so that the count adds none right after a chosen frame, and
    /// none are more than HEADER_INTERVAL apart. The count can still fall
    /// right before a chosen frame.
    #[test]
    fn chosen_frames_carry_the_headers_and_code_nothing_in_time() {
        let len = 44_100 * 3;
        let mono = vec![signal(len, 21, 0)];
        let stereo = vec![signal(len, 21, 0), signal(len, 22, 7000)];
        let ps = Some((
            PsConfig {
                iid_mode: 1,
                icc_mode: 0,
            },
            1,
        ));
        // 11.78 frames: chosen frames 12, 24, 35 and 47, the count
        // between them at 10, 22, 34 and 45, the one at 34 right before
        // 35. 9 frames: chosen frames 9, 18 and 27, and no count, where a
        // count from the first frame would fall right after 9 and 18. 2.5
        // frames: ties, to 3, 5, 8 and 10.
        for period in [11 * 2048 + 1600, 9 * 2048, 5 * 1024] {
            for (channels, ps) in [(&mono, None), (&stereo, None), (&stereo, ps)] {
                let what = format!(
                    "{} channels, ps {}, period {period}",
                    channels.len(),
                    ps.is_some()
                );
                let pair = channels.len() == 2 && ps.is_none();
                let core = config(
                    if ps.is_some() { 1 } else { channels.len() },
                    32_000,
                    Control::Constant,
                );
                let frames = encode_independent(channels, core, ps, Some(period));
                let read = read_independent(&frames, pair);
                let headers: Vec<usize> = (read.iter().enumerate())
                    .filter(|(_, (r, _))| r.sbr_header)
                    .map(|(n, _)| n)
                    .collect();
                for &n in &chosen(period, frames.len()) {
                    let (r, in_time) = &read[n];
                    assert!(r.sbr_header, "{what}: frame {n} without the SBR header");
                    assert!(!in_time, "{what}: frame {n} coded in time");
                    if ps.is_some() {
                        assert_eq!(r.ps_header, Some(true), "{what}: frame {n}");
                    }
                }
                for (n, (r, _)) in read.iter().enumerate() {
                    if ps.is_some() {
                        assert_eq!(r.ps_header, Some(r.sbr_header), "{what}: frame {n}");
                    }
                }
                // The headers are the chosen frames and those
                // HEADER_INTERVAL after the last header.
                let mut expected = Vec::new();
                let chosen = chosen(period, frames.len());
                for n in 0..frames.len() {
                    if chosen.contains(&n)
                        || expected
                            .last()
                            .is_some_and(|&l| n - l >= HEADER_INTERVAL as usize)
                    {
                        expected.push(n);
                    }
                }
                assert_eq!(headers, expected, "{what}");
                let gaps: Vec<usize> = headers.windows(2).map(|w| w[1] - w[0]).collect();
                assert!(
                    gaps.iter().all(|&g| g <= HEADER_INTERVAL as usize),
                    "{what}"
                );
                let first: &[usize] = match period {
                    24_128 => &[0, 10, 12, 22, 24, 34, 35, 45, 47, 57, 59],
                    18_432 => &[0, 9, 18, 27, 36, 45, 54, 63],
                    _ => &[0, 3, 5, 8, 10, 13, 15, 18, 20],
                };
                assert_eq!(headers[..first.len()], *first, "{what}");
            }
        }
    }

    /// Every frame carries the headers exactly where every frame is chosen:
    /// with a period of at most a frame's 2048 samples.
    #[test]
    fn every_frame_carries_the_headers_up_to_a_period_of_a_frame() {
        let core = config(1, 32_000, Control::Constant);
        let encoder = || SbrStreamEncoder::new(core, header()).unwrap();
        assert!(!encoder().every_frame_carries_the_headers());
        for period in [1, 1000, 2047, 2048, 2049, 3072, 4096, 264_600] {
            let encoder = encoder().with_independent_frames(NonZeroU32::new(period).unwrap());
            let every = chosen(period, 10_000).len() == 10_000;
            assert_eq!(every, period <= 2048, "period {period}");
            assert_eq!(
                encoder.every_frame_carries_the_headers(),
                every,
                "period {period}"
            );
        }
    }

    /// Without a period, the stream is the same as before the option: a
    /// header every HEADER_INTERVAL frames from the first; and a period of
    /// HEADER_INTERVAL frames gives the same stream.
    #[test]
    fn without_a_period_the_stream_is_unchanged() {
        let len = 44_100 * 2;
        let stereo = vec![signal(len, 23, 0), signal(len, 24, 3000)];
        let core = config(2, 48_000, Control::Constant);
        let without = encode_independent(&stereo, core, None, None);
        let (plain, _) = encode_with(&stereo, core, header(), 1001);
        assert!(without == plain);
        let every_ten = encode_independent(&stereo, core, None, Some(10 * 2048));
        assert!(without == every_ten);
        let read = read_independent(&without, true);
        for (n, (r, _)) in read.iter().enumerate() {
            assert_eq!(r.sbr_header, n as u64 % HEADER_INTERVAL == 0, "frame {n}");
        }
    }

    /// At the lowest rates accepted, in mono, stereo and with parametric
    /// stereo, at a constant and a mean rate, a header in every frame is
    /// coded within the budgets, and the rate holds: at the constant rate
    /// every frame is one the bit reservoir allows, and at the mean, over
    /// 12 seconds, the stream is within a tenth of the mean and of the
    /// stream without the option.
    ///
    /// At these rates, the shortest frame with the headers is as long as the
    /// mean, so that what any frame takes beyond it is never given back: of
    /// these bursts, most frames are the shortest, and the stream ran over
    /// the mean by 5.6 to 8.3% over 12 seconds, against 1.4 to 1.6% without
    /// the option, by 3.2 to 5.6% over 40, and by 1.7 to 2.8% over 120, as
    /// the steering coarsens the frames that take more. Music, whose frames
    /// are seldom the shortest, stays over, by 15 to 32% at 44.1 kHz.
    #[test]
    fn headers_in_every_frame_keep_the_lowest_rates() {
        let len = 44_100 * 12;
        let mono = vec![signal(len, 25, 0)];
        let stereo = vec![signal(len, 25, 0), signal(len, 26, 7000)];
        let ps = Some((
            PsConfig {
                iid_mode: 1,
                icc_mode: 0,
            },
            1,
        ));
        for (channels, ps) in [(&mono, None), (&stereo, None), (&stereo, ps)] {
            let pair = channels.len() == 2 && ps.is_none();
            let core_channels = if ps.is_some() { 1 } else { channels.len() };
            let new = |bits| match ps {
                None => {
                    SbrStreamEncoder::new(config(core_channels, bits, Control::Constant), header())
                }
                Some((ps, envelopes)) => SbrStreamEncoder::new_parametric_stereo(
                    config(core_channels, bits, Control::Constant),
                    header(),
                    ps,
                    envelopes,
                ),
            };
            let rates: Vec<u32> = (1..200_000).collect();
            let min = rates[rates.partition_point(|&bits| new(bits).is_err())];
            for control in [Control::Constant, Control::Mean] {
                let what = format!("{core_channels} channels, ps {}, {control:?}", ps.is_some());
                let core = config(core_channels, min, control);
                // The mean, over 12 seconds; the constant rate, over 4.
                let seconds = if control == Control::Mean { 12 } else { 4 };
                let channels: Vec<Vec<f64>> = (channels.iter())
                    .map(|c| c[..44_100 * seconds].to_vec())
                    .collect();
                let channels = &channels;
                let every = encode_independent(channels, core, ps, Some(1));
                let read = read_independent(&every, pair);
                assert!(
                    read.iter().all(|(r, in_time)| r.sbr_header && !in_time),
                    "{what}"
                );
                let bytes = |frames: &[Vec<u8>]| frames.iter().map(Vec::len).sum::<usize>();
                let mean = f64::from(min) * 1024.0 / 22_050.0 / 8.0;
                let of_mean = |f: &[Vec<u8>]| bytes(f) as f64 / (f.len() as f64 * mean);
                match control {
                    Control::Constant => {
                        let sbr_core = StreamConfig {
                            sbr_core: true,
                            ..core
                        };
                        let mut reservoir = sbr_core.reservoir().unwrap();
                        for frame in &every {
                            reservoir.spend(frame.len());
                        }
                        let ratio = of_mean(&every);
                        assert!(ratio <= 1.0, "{what}: {ratio}");
                    }
                    _ => {
                        let without = encode_independent(channels, core, ps, None);
                        let (ratio, before) = (of_mean(&every), of_mean(&without));
                        assert!((0.97..1.1).contains(&ratio), "{what}: {ratio}");
                        assert!(ratio - before < 0.08, "{what}: {ratio} against {before}");
                    }
                }
            }
        }
    }
}

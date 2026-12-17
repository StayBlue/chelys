// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The SBR encoder of an element (ISO/IEC 14496-3, 4.B.18.1, Figure
//! 4.B.15): each channel's analysis bank, from whose lower subbands the
//! downsampler makes the AAC core's input at half the sampling frequency,
//! and from whose subbands each frame's SBR payload is estimated.

use std::collections::VecDeque;

use chelys_core::__private::bitstream::BitWriter;

use super::bitstream::{
    ChannelData, ElementData, Grid, Header, MAX_PS_BITS, RATE, TIME_SLOTS, write_extension_data,
};
use super::envelope::{
    self, DeltaCoding, balance_reaches, couple, energies, quantize_balance, quantize_level,
    quantize_mean, quantize_noise, quantize_noise_balance, quantize_noise_level, time_reference,
};
use super::frequency::{BandParameters, BandTables};
use super::noise::{self, ChannelAnalysis, InverseFiltering, LEAD, WINDOW};
use super::qmf::{Analysis, Complex, DownsampledSynthesis};
use crate::channel_configuration::ElementKind;
use crate::ps::bitstream::{Config, PsData};
use crate::raw_data_block::fill::SbrFill;

/// The input samples of a QMF subband sample.
pub const SUBBAND_SAMPLES: usize = 64;

/// The QMF subband samples of a frame.
pub const FRAME_SUBBAND_SAMPLES: usize = RATE * TIME_SLOTS;

/// The QMF subband sample of the encoder's analysis bank at which frame 0
/// starts, counted from that of the first 64 input samples, `-47`: frame
/// `n` starts at `32 * n - 47`.
///
/// The decoder applies a frame's envelopes, from its subband sample `i`,
/// to the subband samples it synthesizes at `i`, which it makes from its
/// analysis bank's subband sample `i - 6` of the core's block, `tHFGen -
/// tHFAdj` before (4.6.18.5, Figure 4.47). That subband sample's window is
/// centred 128.5 samples before the start of the block, which a core
/// decoder gives a block of 1024 core samples late (see [`DELAY`]); the
/// downsampler puts input sample `t` at core sample `(t + 577) / 2` (see
/// [`DOWNSAMPLER_DELAY`]), and the encoder's subband sample `j` is centred
/// at input sample `64 * j - 256.5`. So the decoder's subband sample
/// `i - 6` of frame `n` is the encoder's `32 * n + i - 47`.
///
/// Settled by decoding with ffmpeg and FAAD2 (black box): in signals of
/// bursts 50 ms long, the energies of the band SBR reconstructs follow the
/// original's from one block of 2048 samples to the next, spread by less
/// than 2 dB about their mean difference, where envelopes a frame off
/// would spread them by the bursts' 19 dB;
/// `ffmpeg_decodes_sbr_at_twice_the_core_rate_in_time` and
/// `faad_decodes_sbr_at_twice_the_core_rate_in_time` in
/// `chelys-conformance`'s `aac_sbr`.
///
/// [`DELAY`]: crate::DELAY
/// [`DOWNSAMPLER_DELAY`]: super::qmf::DOWNSAMPLER_DELAY
pub const FRAME_OFFSET: i64 = -47;

/// The most frames between those that carry an `sbr_header()`, so that a
/// decoder that starts within the stream finds one within half a second
/// at a core of 22.05 kHz: "SBR extension data elements with an SBR header
/// part are typically sent twice per second" (4.5.2.8.2.1).
pub const HEADER_INTERVAL: u64 = 10;

/// A channel's analysis and downsampler, its subband samples kept for the
/// frames still to be estimated, and what a decoder holds of it from the
/// frame before.
struct Channel {
    analysis: Analysis,
    downsampler: DownsampledSynthesis,
    /// Subband samples from the encoder's `first` on.
    history: VecDeque<[Complex; 64]>,
    /// The values of the last envelope, as a decoder holds them, and its
    /// resolution, high where set.
    envelope: Option<(Vec<i32>, bool)>,
    /// The values of the last noise floor, as a decoder holds them.
    noise: Option<Vec<i32>>,
    filtering: InverseFiltering,
    /// `bs_add_harmonic` of each band of high resolution, as the frame
    /// before sent them; none where it sent none.
    harmonics: Vec<bool>,
}

impl Channel {
    fn new() -> Self {
        Self {
            analysis: Analysis::new(),
            downsampler: DownsampledSynthesis::new(),
            history: VecDeque::new(),
            envelope: None,
            noise: None,
            filtering: InverseFiltering::default(),
            harmonics: Vec::new(),
        }
    }
}

/// The SBR encoder of an element of a stream: of a single channel
/// element's or channel pair element's channels, each followed by its SBR
/// payload; or a low frequency enhancement channel's, which has none and
/// is only downsampled, of all of its band.
pub struct ElementEncoder {
    kind: ElementKind,
    channels: Vec<Channel>,
    /// The subband samples analyzed of each channel.
    analyzed: i64,
    /// Whether the last frame coded a pair with coupling.
    coupled: Option<bool>,
    /// The band parameters of the last frame's header.
    bands: Option<BandParameters>,
    /// The most of its budget that a payload of four envelopes takes.
    grid_share: f64,
}

impl ElementEncoder {
    /// The encoder of an element of `kind`, whose payloads of four envelopes
    /// take at most `grid_share` of their budgets, as [`GRID_SHARE`].
    pub fn new(kind: ElementKind, grid_share: f64) -> Self {
        Self {
            kind,
            grid_share,
            channels: (0..kind.channels()).map(|_| Channel::new()).collect(),
            analyzed: 0,
            coupled: None,
            bands: None,
        }
    }

    pub fn kind(&self) -> ElementKind {
        self.kind
    }

    /// The most subband samples a channel holds.
    #[cfg(test)]
    pub fn held(&self) -> usize {
        self.channels
            .iter()
            .map(|c| c.history.len())
            .max()
            .unwrap_or(0)
    }

    /// Analyzes the next [`SUBBAND_SAMPLES`] of each channel in `input`,
    /// and appends to each channel's `core` the 32 samples at half the
    /// sampling frequency that its lower subbands, up to the SBR range's
    /// `kx`, give; all of them for a low frequency enhancement channel.
    pub fn push(&mut self, input: &[&[f64]], bands: &BandTables, core: &mut [Vec<f64>]) {
        let x: Vec<[Complex; 64]> = (self.channels.iter_mut().zip(input))
            .map(|(channel, &input)| {
                channel
                    .analysis
                    .analyze(input.try_into().expect("64 samples"))
            })
            .collect();
        self.push_subbands(&x, bands, core);
    }

    /// Takes `x`, the next subband sample of each channel, analyzed
    /// elsewhere, and appends to each channel's `core` the samples at half
    /// the sampling frequency they give, as [`Self::push`] does.
    pub fn push_subbands(
        &mut self,
        x: &[[Complex; 64]],
        bands: &BandTables,
        core: &mut [Vec<f64>],
    ) {
        let kx = if self.kind == ElementKind::Lfe {
            32
        } else {
            bands.kx()
        };
        for ((channel, x), core) in self.channels.iter_mut().zip(x).zip(core) {
            let mut half = [0.0; 32];
            channel.downsampler.synthesize(&x[..kx], &mut half);
            core.extend_from_slice(&half);
            if self.kind != ElementKind::Lfe {
                channel.history.push_back(*x);
            }
        }
        self.analyzed += 1;
    }

    /// Analyzes the next [`SUBBAND_SAMPLES`] of silence of each channel,
    /// for the frames to come only.
    pub fn push_silence(&mut self) {
        let x: Vec<[Complex; 64]> = (self.channels.iter_mut())
            .map(|channel| channel.analysis.analyze(&[0.0; 64]))
            .collect();
        self.push_subbands_only(&x);
    }

    /// Takes `x`, the next subband sample of each channel, analyzed
    /// elsewhere, for the frames to come only, as [`Self::push_silence`]
    /// does.
    pub fn push_subbands_only(&mut self, x: &[[Complex; 64]]) {
        if self.kind != ElementKind::Lfe {
            for (channel, x) in self.channels.iter_mut().zip(x) {
                channel.history.push_back(*x);
            }
        }
        self.analyzed += 1;
    }

    /// Whether frame `n` can be estimated from the subband samples
    /// analyzed.
    pub fn ready(&self, n: u64) -> bool {
        self.analyzed >= window_start(n) + WINDOW as i64
    }

    /// The SBR payload of frame `n`, the next, with `header` where `send`
    /// is set, of at most `budget` bits of fill element (see
    /// [`SbrFill::bits`]), carrying `ps` where given, and the `ps_data()`
    /// it carries: none for a low frequency enhancement channel.
    ///
    /// A payload of four envelopes that takes more than its share of `budget`
    /// (see [`Self::new`]) is estimated again with one envelope, as that of a
    /// [silent](Self::is_silent) frame is at first, and, if that takes more
    /// than `budget`, or more than one fill element holds, made
    /// [flat](Self::flat_bits), its values not depending on the signal, with
    /// `ps`; then, or where `ps` takes more than [`MAX_PS_BITS`], with a
    /// [flat header](PsData::flat_header) in place of a `ps` that has a
    /// header and one that [holds](PsData::hold) the parameters before in
    /// place of one that has none, of bits that do not depend on the signal.
    /// The caller keeps `budget` at or above the bits of a flat payload with
    /// a header.
    ///
    /// # Panics
    ///
    /// If the frame is not [ready](Self::ready).
    pub fn frame(
        &mut self,
        n: u64,
        header: &Header,
        bands: &BandTables,
        send: bool,
        budget: u32,
        ps: Option<&PsData>,
    ) -> Option<(SbrFill, Option<PsData>)> {
        assert!(self.ready(n), "frame {n} before its subband samples");
        if self.kind == ElementKind::Lfe {
            return None;
        }
        let start = window_start(n);
        let windows: Vec<Vec<[Complex; 64]>> = (self.channels.iter())
            .map(|c| window(&c.history, self.analyzed - c.history.len() as i64, start))
            .collect();
        let analyses = self.analyses(&windows, bands);
        // A header resets the decoder that starts with it: nothing is
        // coded in time from before it.
        if send {
            for channel in &mut self.channels {
                channel.envelope = None;
                channel.noise = None;
            }
        }
        self.take_bands(header.bands);
        // Each fallback keeps ps before its own values are made flat:
        // parametric stereo takes few bits, and a frame that holds it, or
        // starts it again flat, narrows the image. A ps_data() that no
        // extension holds is not sent.
        let mut plan = None;
        if ps.is_none_or(|ps| ps.bits() <= MAX_PS_BITS) {
            let plans = [
                (GRID, false, (f64::from(budget) * self.grid_share) as u32),
                (ONE_ENVELOPE, false, budget),
                (ONE_ENVELOPE, true, budget),
            ];
            let skipped = usize::from(Self::is_silent(&analyses, bands));
            for (grid, flat, most) in &plans[skipped..] {
                let next = self.plan(&analyses, grid, header, bands, send, *flat, ps);
                if next.bits() <= *most {
                    plan = Some(next);
                    break;
                }
            }
        }
        let plan = plan.unwrap_or_else(|| {
            let ps = ps.map(|ps| {
                if ps.header {
                    PsData::flat_header(ps.config)
                } else {
                    PsData::hold(ps.config)
                }
            });
            let plan = self.plan(
                &analyses,
                &ONE_ENVELOPE,
                header,
                bands,
                send,
                true,
                ps.as_ref(),
            );
            debug_assert!(plan.bits() <= budget, "a flat payload over its budget");
            plan
        });
        for (state, channel) in plan.states.into_iter().zip(&mut self.channels) {
            state.apply(channel);
        }
        if plan.coupled.is_some() {
            self.coupled = plan.coupled;
        }
        // Drop the subband samples that no later frame reaches.
        let keep_from = window_start(n + 1);
        for channel in &mut self.channels {
            let first = self.analyzed - channel.history.len() as i64;
            let drop = (keep_from - first).clamp(0, channel.history.len() as i64);
            channel.history.drain(..drop as usize);
        }
        Some((SbrFill::new(plan.bytes, plan.len), plan.ps))
    }

    /// Takes the band parameters of a frame's header, `bands`: where they
    /// change, the bands of high resolution that held a sinusoid are those
    /// of other tables, and are forgotten.
    ///
    /// The levels of inverse filtering the decoder holds are kept, by noise
    /// band, as it keeps `bs_invf_mode'` and `bwArray'` whatever the tables,
    /// zero only before the first frame (4.6.18.6.2).
    fn take_bands(&mut self, bands: BandParameters) {
        if self.bands.is_some_and(|last| last != bands) {
            for channel in &mut self.channels {
                channel.harmonics.clear();
            }
        }
        self.bands = Some(bands);
    }

    /// The analysis of each channel's frame of `windows`.
    fn analyses<'a>(
        &self,
        windows: &'a [Vec<[Complex; 64]>],
        bands: &BandTables,
    ) -> Vec<ChannelAnalysis<'a>> {
        (windows.iter().zip(&self.channels))
            .map(|(x, channel)| ChannelAnalysis::new(x, &channel.filtering, bands))
            .collect()
    }

    /// Whether every envelope of [`GRID`] would be sent at the least level in
    /// every band, as one envelope of the same resolution sends them in fewer
    /// bits.
    fn is_silent(analyses: &[ChannelAnalysis], bands: &BandTables) -> bool {
        (analyses.iter())
            .flat_map(|analysis| energies(analysis.frame_samples(), &GRID, bands))
            .flatten()
            .all(|e| quantize_level(decoder_scale(e), false) == 0)
    }

    /// The payload of the frame of `analyses` with `grid`, its values
    /// [flat](Self::flat_bits) where `flat`, carrying `ps`, and what a
    /// decoder holds of each channel after it; of a pair, with or without
    /// coupling, whichever takes fewer bits, but without it where the balance
    /// does not [reach](balance_reaches) and the payload is not flat.
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &self,
        analyses: &[ChannelAnalysis],
        grid: &Grid,
        header: &Header,
        bands: &BandTables,
        send: bool,
        flat: bool,
        ps: Option<&PsData>,
    ) -> Plan {
        let ps = ps.cloned();
        let (data, states, coupled) = match analyses {
            [x] => {
                let (data, state) = single(&self.channels[0], x, grid, header, bands, flat);
                (data, vec![state], None)
            }
            [left, right] => {
                let mut best: Option<(ElementData, [ChannelState; 2], usize, bool)> = None;
                for coupled in [false, true] {
                    // Nothing is coded in time across a change of coupling,
                    // whose values mean other things, nor in a flat payload.
                    let continues = !flat && self.coupled.is_none_or(|c| c == coupled);
                    let Some((data, states)) = pair(
                        &self.channels,
                        [left, right],
                        grid,
                        header,
                        bands,
                        coupled,
                        continues,
                        flat,
                    ) else {
                        continue;
                    };
                    let bits = payload_bits(header, send, &data);
                    if best.as_ref().is_none_or(|b| bits < b.2) {
                        best = Some((data, states, bits, coupled));
                    }
                }
                let (data, states, _, coupled) = best.expect("a pair without coupling");
                (data, Vec::from(states), Some(coupled))
            }
            _ => unreachable!("an element of one or two channels"),
        };
        debug_assert!(data.fits(bands));
        let mut w = BitWriter::new();
        write_extension_data(
            &mut w,
            send.then_some(header),
            header.amp_res,
            &data,
            ps.as_ref(),
        )
        .expect("a header's amp_res, unambiguous");
        let len = w.bit_len();
        Plan {
            bytes: w.into_bytes(),
            len,
            states,
            coupled,
            ps,
        }
    }

    /// The bits of fill element of a flat payload of an element of `kind`
    /// with `header`, where it is sent: of one envelope of low resolution
    /// and one noise floor, each coded in frequency, its values the same in
    /// every band, so that each band after the first takes the codeword of
    /// a difference of 0; with a [flat header](PsData::flat_header), where
    /// it carries parametric stereo of `ps`. They do not depend on the
    /// signal: the most [`Self::frame`] takes of a budget at least as
    /// large, as a frame without a header takes fewer.
    pub fn flat_bits(
        kind: ElementKind,
        header: &Header,
        bands: &BandTables,
        ps: Option<Config>,
    ) -> u32 {
        if kind == ElementKind::Lfe {
            return 0;
        }
        let encoder = Self::new(kind, GRID_SHARE);
        let silence = vec![vec![[Complex::default(); 64]; WINDOW]; kind.channels()];
        let analyses = encoder.analyses(&silence, bands);
        let ps = ps.map(PsData::flat_header);
        (encoder.plan(
            &analyses,
            &ONE_ENVELOPE,
            header,
            bands,
            true,
            true,
            ps.as_ref(),
        ))
        .bits()
    }
}

/// A payload as [`ElementEncoder::plan`] makes it.
struct Plan {
    /// The `len` bits of `sbr_extension_data()`, up to its `bs_fill_bits`.
    bytes: Vec<u8>,
    len: usize,
    states: Vec<ChannelState>,
    /// Of a pair, whether it is coded with coupling.
    coupled: Option<bool>,
    /// The `ps_data()` it carries.
    ps: Option<PsData>,
}

impl Plan {
    /// The bits of its fill element: more than any budget where one fill
    /// element does not hold it.
    fn bits(&self) -> u32 {
        SbrFill::bits_of(self.len).unwrap_or(u32::MAX)
    }
}

/// The grid of a frame, of each of its channels: `FIXFIX`, of four
/// envelopes of low frequency resolution; but [`ONE_ENVELOPE`] where the frame
/// is silent or four take too much of its bits (see [`GRID_SHARE`]).
///
/// Spec reading: 4.B.18.3 has an analysis of the input "used to choose the
/// appropriate time/frequency resolution of the current SBR frame", without
/// saying how. This deliberately departs from it: no analysis is made but for
/// silence, and frames are coded with the finest resolution in time of their
/// class. The bitstream allows that. The patched low band brings its own
/// changes of level into the band, and one envelope a frame, of 46 ms at
/// 44.1 kHz, neither takes them out nor puts the original's in, in steady
/// music too.
//
// Graded with PEAQ (black box) on the tuning set, it gained 0.055, 0.149
// and 0.071 in stereo at 32, 48 and 64 kbit/s, and 0.194 in mono at 24, over
// a grid by the change of the whole SBR range's energy: one envelope of high
// resolution, two where it changed more than twofold between the halves of
// the frame, or four of low resolution where more than eightfold between
// quarters. On 15 of its tracks, grids by the change in each noise band
// graded the higher the lower their limits, and none as high as this; two
// envelopes lost 0.15 to 0.30 to it in stereo at 32 to 64 kbit/s, four of high
// resolution 0.14 and 0.06 at 32 and 48 and up to 0.01 at 64, and steps of
// 3.0 dB 0.04 and 0.05 at 64 and 48. Grids of variable borders, an envelope
// starting at a transient as `lA`, had graded no higher than the grid of one
// to four envelopes.
const GRID: Grid = Grid::FixFix {
    envelopes: 4,
    freq_res: false,
};

/// The most of its budget, the bits that its element's lines and SBR share,
/// that a payload of four envelopes takes, but at the lowest rates (see
/// `has_few_bits` of the module `stream`): one that would take more is of one
/// envelope.
//
// Spec gap: 4.B.18 leaves the split of the bits between the AAC core and SBR
// to the encoder. A payload takes about as many bits at every rate, and the
// steps, which are all that a mean rate is steered by, make none shorter:
// with four envelopes wherever the budget held them, 120 s of music in stereo
// at 44.1 kHz ran 10% over a mean of 7 kbit/s, and at constant rates of 8 to
// 12 kbit/s many frames were left without lines. Graded with PEAQ (black
// box) on 15 tracks of the tuning set, against no such limit, this one gained
// 0.02 in stereo at 12 kbit/s and in mono at 8, and 0.11 and 0.03 with
// parametric stereo at 8 and 10, lost 0.05 in stereo at 10, where PEAQ grades
// frames without lines above those with them, and moved the rates of 11
// to 16 otherwise by less than 0.01. A limit of 0.4 gained up to 0.05 more at
// 8 to 12, but lost 0.03 with parametric stereo at 16, and reached frames
// at 24 kbit/s, which this one leaves as they are; a third lost 0.08 at 16.
pub const GRID_SHARE: f64 = 0.45;

/// The grid of a frame that is silent, or whose payload of [`GRID`] would
/// take too much of its bits: of one envelope of low resolution.
const ONE_ENVELOPE: Grid = Grid::FixFix {
    envelopes: 1,
    freq_res: false,
};

/// `values` made flat: each the mean of its envelope's or noise floor's,
/// rounded to a multiple of `delta`.
fn flatten(values: Vec<Vec<i32>>, delta: i32) -> Vec<Vec<i32>> {
    (values.into_iter())
        .map(|v| {
            let mean = f64::from(v.iter().sum::<i32>()) / v.len() as f64;
            let flat = (mean / f64::from(delta)).round() as i32 * delta;
            vec![flat; v.len()]
        })
        .collect()
}

/// The encoder's subband sample at which frame `n`'s analysis starts,
/// [`LEAD`] before the frame.
fn window_start(n: u64) -> i64 {
    FRAME_SUBBAND_SAMPLES as i64 * n as i64 + FRAME_OFFSET - LEAD as i64
}

/// [`WINDOW`] subband samples of `history`, which starts at the encoder's
/// subband sample `first`, from `start`: silence before the first.
fn window(history: &VecDeque<[Complex; 64]>, first: i64, start: i64) -> Vec<[Complex; 64]> {
    (0..WINDOW as i64)
        .map(|i| {
            let j = start + i - first;
            if j < 0 {
                [Complex::default(); 64]
            } else {
                history[j as usize]
            }
        })
        .collect()
}

/// The bits of the payload of `data`, as [`ElementEncoder::frame`] writes
/// it.
fn payload_bits(header: &Header, send: bool, data: &ElementData) -> usize {
    let mut w = BitWriter::new();
    write_extension_data(&mut w, send.then_some(header), header.amp_res, data, None)
        .expect("a header's amp_res, unambiguous");
    w.bit_len()
}

/// What a decoder holds of a channel after a frame.
struct ChannelState {
    envelope: (Vec<i32>, bool),
    noise: Vec<i32>,
    modes: Vec<u8>,
    harmonics: Vec<bool>,
}

impl ChannelState {
    fn apply(self, channel: &mut Channel) {
        channel.envelope = Some(self.envelope);
        channel.noise = Some(self.noise);
        channel.filtering.update(&self.modes);
        channel.harmonics = self.harmonics;
    }
}

/// The energies of the envelopes scaled to those of a decoder, whose core
/// gives samples at a full scale of 32768 (see `filterbank::PCM_SCALE`):
/// the encoder's analysis bank's energies at that scale are its own (see
/// `qmf`'s `the_analysis_is_in_the_scale_of_the_decoders`).
///
/// Settled by decoding with ffmpeg and FAAD2 (black box): the band SBR
/// reconstructs comes out at the original's energies, within 2.5 dB on
/// average; `ffmpeg_decodes_sbr_at_twice_the_core_rate_in_time` and
/// `faad_decodes_sbr_at_twice_the_core_rate_in_time` in
/// `chelys-conformance`'s `aac_sbr`.
fn decoder_scale(e: f64) -> f64 {
    e * crate::filterbank::PCM_SCALE * crate::filterbank::PCM_SCALE
}

/// `energies` [at the decoder's scale](decoder_scale).
fn scaled(mut energies: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    for e in energies.iter_mut().flatten() {
        *e = decoder_scale(*e);
    }
    energies
}

/// The quantized level and balance of each band of each envelope of a
/// coupled pair, from the energies of its channels `left` and `right`, at
/// the decoder's scale.
fn coupled_values(left: &[Vec<f64>], right: &[Vec<f64>], amp_res: bool) -> [Vec<Vec<i32>>; 2] {
    let [mean, ratio] = couple(left, right);
    let level = (mean.iter())
        .map(|e| e.iter().map(|&e| quantize_mean(e, amp_res)).collect())
        .collect();
    let balance = (ratio.iter())
        .map(|e| e.iter().map(|&r| quantize_balance(r, amp_res)).collect())
        .collect();
    [level, balance]
}

/// The coded values of a channel, delta coded from what `channel`'s
/// decoder holds, where `continues` lets them be.
#[allow(clippy::too_many_arguments)]
fn code_channel(
    channel: &Channel,
    continues: bool,
    grid: &Grid,
    bands: &BandTables,
    mut envelopes: Vec<Vec<i32>>,
    mut noise: Vec<Vec<i32>>,
    env_coding: &DeltaCoding,
    noise_coding: &DeltaCoding,
    modes: Vec<u8>,
    harmonics: Vec<bool>,
) -> (ChannelData, ChannelState) {
    let previous_envelope = (channel.envelope.as_ref())
        .filter(|_| continues)
        .map(|(values, high)| time_reference(values, *high, grid.freq_res(0), bands));
    let (df_env, sent_env, _) =
        envelope::code(env_coding, &mut envelopes, previous_envelope, |prev, l| {
            time_reference(prev, grid.freq_res(l - 1), grid.freq_res(l), bands)
        });
    let previous_noise = channel.noise.clone().filter(|_| continues);
    let (df_noise, sent_noise, _) =
        envelope::code(noise_coding, &mut noise, previous_noise, |prev, _| {
            prev.to_vec()
        });
    let last = grid.envelopes() - 1;
    let state = ChannelState {
        envelope: (envelopes[last].clone(), grid.freq_res(last)),
        noise: noise[noise.len() - 1].clone(),
        modes: modes.clone(),
        harmonics: harmonics.clone(),
    };
    (
        ChannelData {
            df_env,
            df_noise,
            invf: modes,
            envelopes: sent_env,
            noise: sent_noise,
            add_harmonic: harmonics.contains(&true).then_some(harmonics),
        },
        state,
    )
}

/// A channel's energies of the envelopes of `grid`, its noise floors, all
/// the same, and its sinusoids to add (none where `flat`), the levels
/// `modes` of inverse filtering applied: the energies of a band with a
/// sinusoid made what the decoder needs to give the band the original's (see
/// [`with_sinusoids`]).
fn estimate(
    channel: &Channel,
    analysis: &ChannelAnalysis,
    modes: &[u8],
    grid: &Grid,
    bands: &BandTables,
    flat: bool,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<bool>) {
    // Spec reading: 4.B.18.5 has the noise floor scalefactors "estimated once
    // or twice per SBR frame dependent on the number of spectral envelopes".
    // This deliberately departs from it: they are estimated once, over the
    // frame, and sent for each noise floor the grid has, the second in
    // time, as no difference. A prediction over half a frame tells tones from
    // noise less surely, and the second's values took about 20 bits a frame
    // from the core.
    let mut q = noise::noise_floor(analysis, modes, bands);
    // A grid of FIXFIX has one resolution.
    let table = bands.envelope(grid.freq_res(0));
    let harmonics = if flat {
        Vec::new()
    } else {
        noise::missing_tones(analysis, modes, bands, &channel.harmonics, table)
    };
    noise::keep_noise_beside_sinusoids(analysis, &harmonics, bands, table, &mut q);
    let q = vec![q; grid.noise_floors()];
    let e = with_sinusoids(
        energies(analysis.frame_samples(), grid, bands),
        grid,
        bands,
        &harmonics,
        &q,
    );
    (e, q, harmonics)
}

/// `energies`, of the envelopes of `grid`, with those of each band that
/// holds a sinusoid of `harmonics` raised where the decoder could not give
/// the band the original's energy from them, `q` the noise floors.
///
/// Spec gap: 4.B.18.5 says that "the level of the tonal component is
/// implicitly coded by the SBR envelope and the noise floor scalefactors",
/// and not how. In a band of `N` subbands with `s` sinusoids, envelope
/// `E` and noise floor `Q`, the decoder gives each sinusoid `E / (1 +
/// Q)`, each subband of the generated band `E * Q / (1 + Q)`, and each
/// subband without a sinusoid as much noise (4.6.18.7.4 and 4.6.18.7.5):
/// short of the band's `N * E`, which its
/// limiter's boost makes up, by a factor of at most [`MAX_BOOST`]. Where
/// that is not enough, as in a band of more than 2 subbands with `Q`
/// small, as a missing tone leaves it, the energy sent is raised by what
/// the boost lacks. The boost is taken as the band's own, though the
/// decoder computes it over a limiter band, which may hold other bands.
///
/// It takes `grid` as `FIXFIX`, as [`GRID`] and [`ONE_ENVELOPE`] are: of
/// no envelope `lA` (Table 4.195), after a frame of none, so that the
/// decoder adds each sinusoid from the frame's start, and noise in every
/// envelope.
//
// Settled by decoding with ffmpeg and FAAD2 (black box): a tone at the
// middle of a band of 3 subbands or more, sent as a sinusoid, decodes at
// its level, within 1.5 dB, its band's energy raised by what the boost
// lacks, and 3.1 dB low unraised;
// `ffmpeg_and_faad_decode_a_missing_tone_at_its_level` in
// `chelys-conformance`'s `aac_sbr`.
fn with_sinusoids(
    mut energies: Vec<Vec<f64>>,
    grid: &Grid,
    bands: &BandTables,
    harmonics: &[bool],
    q: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    if !harmonics.contains(&true) {
        return energies;
    }
    let (te, tq) = (grid.borders(), grid.noise_borders());
    debug_assert!(matches!(grid, Grid::FixFix { .. }), "{grid:?}");
    // The subband of each sinusoid, the middle of its band
    // (4.6.18.7.2).
    let sinusoids: Vec<usize> = (0..bands.n_high())
        .filter(|&i| harmonics[i])
        .map(|i| (bands.high[i] + bands.high[i + 1]) / 2)
        .collect();
    for (l, envelope) in energies.iter_mut().enumerate() {
        let floor = (tq.windows(2))
            .position(|t| t[0] <= te[l] && te[l] < t[1])
            .expect("an envelope within a noise floor");
        let table = bands.envelope(grid.freq_res(l));
        for (band, e) in table.windows(2).zip(envelope.iter_mut()) {
            let (kl, kh) = (band[0], band[1]);
            let s = sinusoids.iter().filter(|&&m| kl <= m && m < kh).count();
            if s == 0 {
                continue;
            }
            let noise_band = (bands.noise.windows(2))
                .position(|w| w[0] <= kl && kl < w[1])
                .expect("an envelope band within a noise band");
            let q = q[floor][noise_band];
            let (n, s) = ((kh - kl) as f64, s as f64);
            // The band's energy as the decoder gives it before its boost,
            // over the original's.
            let given = (s + (2.0 * n - s) * q) / (n * (1.0 + q));
            *e *= (1.0 / (given * MAX_BOOST)).max(1.0);
        }
    }
    energies
}

/// The most the decoder's limiter raises the energy of a limiter band by
/// to make up what it lost (`GBoost`, 4.6.18.7.5), 1.584893192 squared.
const MAX_BOOST: f64 = 1.584_893_192 * 1.584_893_192;

/// The payload of a single channel element, its values flat where
/// `flat` (see [`ElementEncoder::flat_bits`]).
fn single(
    channel: &Channel,
    analysis: &ChannelAnalysis,
    grid: &Grid,
    header: &Header,
    bands: &BandTables,
    flat: bool,
) -> (ElementData, ChannelState) {
    let amp_res = header.amp_res && !grid.forces_fine_steps();
    let modes = noise::inverse_filtering(&[analysis], bands);
    let (e, q, harmonics) = estimate(channel, analysis, &modes, grid, bands, flat);
    let envelopes: Vec<Vec<i32>> = (e.iter())
        .map(|e| {
            e.iter()
                .map(|&e| quantize_level(decoder_scale(e), amp_res))
                .collect()
        })
        .collect();
    let noise: Vec<Vec<i32>> = (q.iter())
        .map(|q| q.iter().map(|&q| quantize_noise(q)).collect())
        .collect();
    let (envelopes, noise) = if flat {
        (flatten(envelopes, 1), flatten(noise, 1))
    } else {
        (envelopes, noise)
    };
    let (data, state) = code_channel(
        channel,
        !flat,
        grid,
        bands,
        envelopes,
        noise,
        &DeltaCoding::envelope(false, amp_res),
        &DeltaCoding::noise(false),
        modes,
        harmonics,
    );
    (ElementData::Single(grid.clone(), data), state)
}

/// The payload of a channel pair element, with or without coupling, both
/// channels of `grid`. Its values are flat where `flat` (see
/// [`ElementEncoder::flat_bits`]). None with coupling where it is not flat
/// and the balance does not [reach](balance_reaches).
#[allow(clippy::too_many_arguments)]
fn pair(
    channels: &[Channel],
    analyses: [&ChannelAnalysis; 2],
    grid: &Grid,
    header: &Header,
    bands: &BandTables,
    coupled: bool,
    continues: bool,
    flat: bool,
) -> Option<(ElementData, [ChannelState; 2])> {
    let amp_res = header.amp_res && !grid.forces_fine_steps();
    if coupled {
        let modes = noise::inverse_filtering(&analyses, bands);
        let (el, ql, hl) = estimate(&channels[0], analyses[0], &modes, grid, bands, flat);
        let (er, qr, hr) = estimate(&channels[1], analyses[1], &modes, grid, bands, flat);
        let (el, er) = (scaled(el), scaled(er));
        if !flat && !balance_reaches(&el, &er) {
            return None;
        }
        let [level, balance] = coupled_values(&el, &er, amp_res);
        let noise_level: Vec<Vec<i32>> = (ql.iter().zip(&qr))
            .map(|(l, r)| {
                l.iter()
                    .zip(r)
                    .map(|(&l, &r)| quantize_noise_level(l, r))
                    .collect()
            })
            .collect();
        let noise_balance: Vec<Vec<i32>> = (ql.iter().zip(&qr))
            .map(|(l, r)| {
                l.iter()
                    .zip(r)
                    .map(|(&l, &r)| quantize_noise_balance(l, r))
                    .collect()
            })
            .collect();
        // The balance's values are even (4.6.18.3.6).
        let (level, balance, noise_level, noise_balance) = if flat {
            (
                flatten(level, 1),
                flatten(balance, 2),
                flatten(noise_level, 1),
                flatten(noise_balance, 2),
            )
        } else {
            (level, balance, noise_level, noise_balance)
        };
        let (c0, s0) = code_channel(
            &channels[0],
            continues,
            grid,
            bands,
            level,
            noise_level,
            &DeltaCoding::envelope(false, amp_res),
            &DeltaCoding::noise(false),
            modes.clone(),
            hl,
        );
        let (mut c1, s1) = code_channel(
            &channels[1],
            continues,
            grid,
            bands,
            balance,
            noise_balance,
            &DeltaCoding::envelope(true, amp_res),
            &DeltaCoding::noise(true),
            modes,
            hr,
        );
        // The second channel sends no levels of its own.
        c1.invf = Vec::new();
        Some((ElementData::Coupled(grid.clone(), [c0, c1]), [s0, s1]))
    } else {
        let mut coded = (analyses.into_iter().zip(channels)).map(|(analysis, channel)| {
            let modes = noise::inverse_filtering(&[analysis], bands);
            let (e, q, harmonics) = estimate(channel, analysis, &modes, grid, bands, flat);
            let envelopes: Vec<Vec<i32>> = (e.iter())
                .map(|e| {
                    e.iter()
                        .map(|&e| quantize_level(decoder_scale(e), amp_res))
                        .collect()
                })
                .collect();
            let noise: Vec<Vec<i32>> = (q.iter())
                .map(|q| q.iter().map(|&q| quantize_noise(q)).collect())
                .collect();
            let (envelopes, noise) = if flat {
                (flatten(envelopes, 1), flatten(noise, 1))
            } else {
                (envelopes, noise)
            };
            code_channel(
                channel,
                continues,
                grid,
                bands,
                envelopes,
                noise,
                &DeltaCoding::envelope(false, amp_res),
                &DeltaCoding::noise(false),
                modes,
                harmonics,
            )
        });
        let (c0, s0) = coded.next().expect("left");
        let (c1, s1) = coded.next().expect("right");
        let data = ElementData::Independent([grid.clone(), grid.clone()], [c0, c1]);
        Some((data, [s0, s1]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbr::frequency::BandParameters;

    fn parameters() -> BandParameters {
        BandParameters {
            start_freq: 5,
            stop_freq: 9,
            freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
            alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
            xover_band: 0,
            noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
        }
    }

    fn tables() -> BandTables {
        BandTables::new(44_100, parameters()).unwrap()
    }

    /// A band of high resolution with a sinusoid keeps its energy where
    /// the decoder's boost makes up what the sinusoid and the noise floor
    /// leave short of it, and is raised by what the boost lacks where they
    /// leave more; bands without one keep theirs.
    #[test]
    fn a_band_with_a_sinusoid_is_raised_by_what_the_boost_lacks() {
        let t = tables();
        let grid = Grid::FixFix {
            envelopes: 1,
            freq_res: true,
        };
        let width = |i: usize| (t.high[i + 1] - t.high[i]) as f64;
        let two = (0..t.n_high()).find(|&i| width(i) == 2.0).unwrap();
        let four = (0..t.n_high()).find(|&i| width(i) == 4.0).unwrap();
        let mut harmonics = vec![false; t.n_high()];
        harmonics[two] = true;
        harmonics[four] = true;
        let energies = vec![vec![1.0; t.n_high()]];
        let raised =
            |q: f64| with_sinusoids(energies.clone(), &grid, &t, &harmonics, &[vec![q; t.n_q()]]);
        // Without noise, the sinusoid alone gives 1 / N of the band.
        let e = raised(0.0);
        assert_eq!(e[0][two], 1.0);
        assert!((e[0][four] - 4.0 / MAX_BOOST).abs() < 1e-12);
        let others: Vec<usize> = (0..t.n_high()).filter(|&i| !harmonics[i]).collect();
        assert!(others.iter().all(|&i| e[0][i] == 1.0));
        // With Q = 1, the band of 4 gets (1 + 4 + 3) / 2 of 4: boost enough.
        assert_eq!(raised(1.0)[0][four], 1.0);
    }

    /// A band only in the left channel of a coupled pair is panned fully
    /// left, however quiet, down to the least energy its level sends: the
    /// epsilon of the ratio does not pull it to the middle.
    #[test]
    fn a_quiet_band_in_one_channel_is_panned_to_it() {
        // Energies whose levels are 1, 6 and 13 steps of 1.5 dB above the
        // least sent.
        let left = vec![vec![2.0 * 1.6 * 64.0, 2.0 * 8.0 * 64.0, 2.0 * 90.0 * 64.0]];
        let right = vec![vec![0.0; 3]];
        for amp_res in [false, true] {
            let [level, balance] = coupled_values(&left, &right, amp_res);
            assert!(level[0].iter().all(|&e| e > 0), "{level:?}");
            let full = 2 * crate::sbr::envelope::pan_offset(amp_res);
            assert!(balance[0].iter().all(|&b| b == full), "{balance:?}");
            let [_, balance] = coupled_values(&right, &left, amp_res);
            assert!(balance[0].iter().all(|&b| b == 0), "{balance:?}");
        }
    }

    /// An encoder of `kind` ready for a frame past the first subband
    /// sample, and that frame's number: `x(c, i)` the subbands of channel `c`
    /// at subband sample `i`.
    fn ready(kind: ElementKind, x: impl Fn(usize, i64) -> [Complex; 64]) -> (ElementEncoder, u64) {
        let mut encoder = ElementEncoder::new(kind, GRID_SHARE);
        while !encoder.ready(2) {
            let i = encoder.analyzed;
            let x: Vec<_> = (0..kind.channels()).map(|c| x(c, i)).collect();
            encoder.push_subbands_only(&x);
        }
        (encoder, 2)
    }

    /// Subbands of noise of the amplitude `gain`, of channel `c` at subband
    /// sample `i`.
    fn noise(gain: f64, c: usize, i: i64) -> [Complex; 64] {
        let mut state = (i as u32 * 2 + c as u32 + 1).wrapping_mul(0x9E37_79B9);
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            gain * (f64::from(state) / f64::from(u32::MAX) * 2.0 - 1.0)
        };
        std::array::from_fn(|_| Complex {
            re: next(),
            im: next(),
        })
    }

    /// The payload of frame `n` of `encoder` with `grid`, not flat.
    fn plan_of(encoder: &ElementEncoder, n: u64, grid: &Grid) -> Plan {
        let windows: Vec<_> = (encoder.channels.iter())
            .map(|c| window(&c.history, 0, window_start(n)))
            .collect();
        let bands = tables();
        let analyses = encoder.analyses(&windows, &bands);
        let header = Header::new(parameters(), false);
        encoder.plan(&analyses, grid, &header, &bands, true, false, None)
    }

    /// A frame whose budget does not hold four envelopes, but one, is sent
    /// one that is not flat.
    #[test]
    fn a_frame_over_its_budget_is_sent_one_envelope() {
        let (header, bands) = (Header::new(parameters(), false), tables());
        // Every other band 20 dB down.
        let quieter = |k: usize| bands.low.iter().filter(|&&border| border <= k).count() % 2 == 0;
        let (mut encoder, n) = ready(ElementKind::Single, |c, i| {
            let (loud, quiet) = (noise(0.1, c, i), noise(0.01, c, i));
            std::array::from_fn(|k| if quieter(k) { quiet[k] } else { loud[k] })
        });
        let one = plan_of(&encoder, n, &ONE_ENVELOPE).bits();
        assert!(plan_of(&encoder, n, &GRID).bits() > one);
        assert!(ElementEncoder::flat_bits(ElementKind::Single, &header, &bands, None) < one);
        let (fill, _) = encoder.frame(n, &header, &bands, true, one, None).unwrap();
        assert_eq!(fill.bits(), one);
    }

    /// A frame is sent four envelopes up to [`GRID_SHARE`] of its budget, and
    /// one above that, though the budget holds four.
    #[test]
    fn four_envelopes_take_at_most_their_share_of_the_budget() {
        let (header, bands) = (Header::new(parameters(), false), tables());
        for kind in [ElementKind::Single, ElementKind::Pair] {
            let sent = |budget| {
                let (mut encoder, n) = ready(kind, |c, i| noise(0.1, c, i));
                let (fill, _) = (encoder.frame(n, &header, &bands, true, budget, None)).unwrap();
                fill.bits()
            };
            let (encoder, n) = ready(kind, |c, i| noise(0.1, c, i));
            let [four, one] = [GRID, ONE_ENVELOPE].map(|grid| plan_of(&encoder, n, &grid).bits());
            let least = (f64::from(four) / GRID_SHARE).ceil() as u32;
            assert!(four < least && one < four, "{kind:?}");
            assert_eq!([sent(least), sent(least - 1), sent(four)], [four, one, one]);
        }
    }

    /// Silence, and noise too faint to be sent at more than the least level,
    /// are sent one envelope, and louder noise four.
    #[test]
    fn a_silent_frame_is_sent_one_envelope() {
        let (header, bands) = (Header::new(parameters(), false), tables());
        for (gain, grid) in [(0.0, ONE_ENVELOPE), (1e-5, ONE_ENVELOPE), (0.1, GRID)] {
            for kind in [ElementKind::Single, ElementKind::Pair] {
                let (mut encoder, n) = ready(kind, |c, i| noise(gain, c, i));
                let expected = plan_of(&encoder, n, &grid).bits();
                let (fill, _) =
                    (encoder.frame(n, &header, &bands, true, SbrFill::MAX_BITS, None)).unwrap();
                assert_eq!(fill.bits(), expected, "{kind:?}, {gain}");
            }
        }
    }

    /// A pair is coded with coupling where the channels are alike, or one is
    /// 30 dB below the other, and without it where one is 50 dB below, or
    /// silent, beyond what the balance reaches.
    #[test]
    fn a_pair_beyond_the_balance_is_not_coupled() {
        for (gain, coupled) in [(1.0, true), (0.03, true), (0.003, false), (0.0, false)] {
            // The same noise in both channels, cheaper to couple.
            let (encoder, n) = ready(ElementKind::Pair, |c, i| noise([0.3, 0.3 * gain][c], 0, i));
            for grid in [GRID, ONE_ENVELOPE] {
                let plan = plan_of(&encoder, n, &grid);
                assert_eq!(plan.coupled, Some(coupled), "{gain}, {grid:?}");
            }
        }
    }

    /// A change of the band tables forgets the sinusoids of the frame
    /// before, and keeps the levels of inverse filtering; the same tables
    /// again, as each header repeats them, keep both.
    #[test]
    fn a_change_of_bands_forgets_the_sinusoids_before() {
        let mut encoder = ElementEncoder::new(ElementKind::Single, GRID_SHARE);
        let bands = BandParameters {
            start_freq: 5,
            stop_freq: 9,
            freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
            alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
            xover_band: 0,
            noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
        };
        encoder.take_bands(bands);
        let channel = &mut encoder.channels[0];
        channel.harmonics = vec![true; 4];
        channel.filtering.update(&[3, 2]);
        let filtering = channel.filtering.clone();
        encoder.take_bands(bands);
        assert_eq!(encoder.channels[0].harmonics, vec![true; 4]);
        encoder.take_bands(BandParameters {
            start_freq: 6,
            ..bands
        });
        assert!(encoder.channels[0].harmonics.is_empty());
        assert_eq!(encoder.channels[0].filtering, filtering);
    }

    /// A `ps_data()` valid but longer than an extension holds makes the
    /// frame flat, with a flat PS header in its place, of a header frame;
    /// with a hold, of another.
    #[test]
    fn a_ps_data_longer_than_an_extension_holds_falls_back() {
        use crate::ps::bitstream::Envelope;

        let config = Config {
            iid_mode: 4,
            icc_mode: 1,
        };
        let iid: Vec<i32> = (0..config.iid_bands())
            .map(|b| if b % 2 == 0 { 15 } else { -15 })
            .collect();
        let icc: Vec<i32> = (0..config.icc_bands())
            .map(|b| if b % 2 == 0 { 0 } else { 7 })
            .collect();
        let header = Header::new(parameters(), false);
        let bands = tables();
        for send in [true, false] {
            let big = PsData {
                config,
                header: send,
                iid: vec![Envelope::of(&iid, None, false); 4],
                icc: vec![Envelope::of(&icc, None, false); 4],
            };
            assert!(big.is_valid() && big.bits() > MAX_PS_BITS);
            let mut encoder = ElementEncoder::new(ElementKind::Single, GRID_SHARE);
            while !encoder.ready(0) {
                encoder.push_silence();
            }
            let (_, sent) =
                (encoder.frame(0, &header, &bands, send, SbrFill::MAX_BITS, Some(&big))).unwrap();
            let expected = if send {
                PsData::flat_header(config)
            } else {
                PsData::hold(config)
            };
            assert_eq!(sent, Some(expected), "send {send}");
        }
    }

    /// A pair whose bands of low resolution are silent and at one of three
    /// levels by turns, from band to band and from quarter to quarter of a
    /// frame, and otherwise in each channel, asks for a payload longer than a fill
    /// element holds, which falls back to one that is not.
    #[test]
    fn a_payload_longer_than_a_fill_element_falls_back() {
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
        let bands = BandTables::new(32_000, header.bands).unwrap();
        let mut encoder = ElementEncoder::new(ElementKind::Pair, GRID_SHARE);
        // A frame that starts past the first subband sample.
        let n = 2;
        while !encoder.ready(n) {
            let quarter = (encoder.analyzed - FRAME_OFFSET).div_euclid(8) as usize;
            let x = [1, 2].map(|c| {
                std::array::from_fn(|k| Complex {
                    re: if (k / 2 / c + quarter) % 2 == 0 {
                        [3.0, 0.1, 0.01][k / 2 % 3]
                    } else {
                        0.0
                    },
                    im: 0.0,
                })
            });
            encoder.push_subbands_only(&x);
        }
        let windows: Vec<_> = (encoder.channels.iter())
            .map(|c| window(&c.history, 0, window_start(n)))
            .collect();
        let analyses = encoder.analyses(&windows, &bands);
        let asked = encoder.plan(&analyses, &GRID, &header, &bands, true, false, None);
        assert!(asked.bits() > SbrFill::MAX_BITS, "{}", asked.len);
        let (fill, _) = encoder
            .frame(n, &header, &bands, true, SbrFill::MAX_BITS, None)
            .unwrap();
        assert!(fill.bits() <= SbrFill::MAX_BITS);
    }
}

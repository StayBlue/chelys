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
    self, DeltaCoding, couple, energies, quantize_balance, quantize_level, quantize_mean,
    quantize_noise, quantize_noise_balance, quantize_noise_level, time_reference,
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
}

impl ElementEncoder {
    pub fn new(kind: ElementKind) -> Self {
        Self {
            kind,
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
    pub fn push(&mut self, input: &[&[f64]], kx: usize, core: &mut [Vec<f64>]) {
        let x: Vec<[Complex; 64]> = (self.channels.iter_mut().zip(input))
            .map(|(channel, input)| {
                let mut x = [Complex::default(); 64];
                let block: &[f64; 64] = (*input).try_into().expect("64 samples");
                channel.analysis.analyze(block, &mut x);
                x
            })
            .collect();
        self.push_subbands(&x, kx, core);
    }

    /// Takes `x`, the next subband sample of each channel, analyzed
    /// elsewhere, and appends to each channel's `core` the samples at half
    /// the sampling frequency they give, as [`Self::push`] does.
    pub fn push_subbands(&mut self, x: &[[Complex; 64]], kx: usize, core: &mut [Vec<f64>]) {
        let kx = if self.kind == ElementKind::Lfe {
            32
        } else {
            kx
        };
        for ((channel, x), core) in self.channels.iter_mut().zip(x).zip(core) {
            let mut low = [Complex::default(); 32];
            low[..kx].copy_from_slice(&x[..kx]);
            let mut half = [0.0; 32];
            channel.downsampler.synthesize(&low, &mut half);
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
            .map(|channel| {
                let mut x = [Complex::default(); 64];
                channel.analysis.analyze(&[0.0; 64], &mut x);
                x
            })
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
    /// A payload estimated as the signal asks that takes more than
    /// `budget`, or more than one fill element holds, is estimated again
    /// with one envelope of low resolution, and, if that takes more too,
    /// made [flat](Self::flat_bits), its values not depending on the
    /// signal, with `ps`; then, or where `ps` takes more than
    /// [`MAX_PS_BITS`], with a [flat header](PsData::flat_header) in place
    /// of a `ps` that has a header and one that [holds](PsData::hold) the
    /// parameters before in place of one that has none, of bits that do
    /// not depend on the signal. The caller keeps `budget` at or above the
    /// bits of a flat payload with a header.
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
        // A header resets the decoder that starts with it: nothing is
        // coded in time from before it.
        if send {
            for channel in &mut self.channels {
                channel.envelope = None;
                channel.noise = None;
            }
        }
        self.take_bands(header.bands);
        let chosen: Vec<Grid> = windows.iter().map(|x| choose_grid(x, bands)).collect();
        // Each fallback keeps ps before its own values are made flat:
        // parametric stereo takes few bits, and a frame that holds it, or
        // starts it again flat, narrows the image. A ps_data() that no
        // extension holds is not sent.
        let mut plan = None;
        if ps.is_none_or(|ps| ps.bits() <= MAX_PS_BITS) {
            let one = || one_envelope(windows.len());
            for (grids, flat) in [(chosen, false), (one(), false), (one(), true)] {
                let next = self.plan(&windows, grids, header, bands, send, flat, ps);
                if next.bits() <= budget {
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
                &windows,
                one_envelope(windows.len()),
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

    /// The payload of the frame of `windows` with `grids`, its values
    /// [flat](Self::flat_bits) where `flat`, carrying `ps`, and what a
    /// decoder holds of each channel after it; of a pair, with or without
    /// coupling, whichever takes fewer bits.
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &self,
        windows: &[Vec<[Complex; 64]>],
        grids: Vec<Grid>,
        header: &Header,
        bands: &BandTables,
        send: bool,
        flat: bool,
        ps: Option<&PsData>,
    ) -> Plan {
        let ps = ps.cloned();
        let (data, states, coupled) = match windows {
            [x] => {
                let (data, state) = single(&self.channels[0], x, &grids[0], header, bands, flat);
                (data, vec![state], None)
            }
            [left, right] => {
                let mut best: Option<(ElementData, [ChannelState; 2], usize, bool)> = None;
                for coupled in [false, true] {
                    // Nothing is coded in time across a change of coupling,
                    // whose values mean other things, nor in a flat payload.
                    let continues = !flat && self.coupled.is_none_or(|c| c == coupled);
                    let grids = [grids[0].clone(), grids[1].clone()];
                    let (data, states) = pair(
                        &self.channels,
                        [left, right],
                        grids,
                        header,
                        bands,
                        coupled,
                        continues,
                        flat,
                    );
                    let bits = payload_bits(header, send, &data);
                    if best.as_ref().is_none_or(|b| bits < b.2) {
                        best = Some((data, states, bits, coupled));
                    }
                }
                let (data, states, _, coupled) = best.expect("two candidates");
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
        let encoder = Self::new(kind);
        let silence = vec![vec![[Complex::default(); 64]; WINDOW]; kind.channels()];
        let grids = one_envelope(kind.channels());
        let ps = ps.map(PsData::flat_header);
        (encoder.plan(&silence, grids, header, bands, true, true, ps.as_ref())).bits()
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

/// The grids of a frame of one envelope of low resolution, for each of
/// `channels`.
fn one_envelope(channels: usize) -> Vec<Grid> {
    vec![
        Grid::FixFix {
            envelopes: 1,
            freq_res: false,
        };
        channels
    ]
}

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

/// The grid of a frame from a channel's subband samples.
///
/// Spec gap: 4.B.18.3 leaves the choice of the grid to the encoder. A
/// frame is coded as `FIXFIX`, of envelopes of high frequency resolution:
/// one; or two, where the energy of the SBR range in one half of the frame
/// is more than twice that in the other; or four of low resolution, where
/// that of a quarter of the frame is more than 8 times that of the quarter
/// next to it. Each channel's grid is chosen from its own energies, which
/// another channel's would hide; a coupled pair takes that of the more
/// envelopes (see [`pair`]).
//
// Grids of variable borders, an envelope starting at a transient as `lA`,
// graded lower than these with PEAQ (black box): on the tuning set, -0.001
// to -0.008 at each rate, the best of their variants -0.002 at stereo 48
// kbit/s and -0.000 at mono 24.
fn choose_grid(x: &[[Complex; 64]], bands: &BandTables) -> Grid {
    let (kx, end) = (bands.kx(), bands.kx() + bands.m());
    let quarter = FRAME_SUBBAND_SAMPLES / 4;
    let energy = |from: usize, to: usize| -> f64 {
        x[LEAD + from..LEAD + to]
            .iter()
            .map(|row| row[kx..end].iter().map(|s| s.norm_sqr()).sum::<f64>())
            .sum::<f64>()
            + 1e-3
    };
    let quarters: Vec<f64> = (0..4)
        .map(|q| energy(q * quarter, (q + 1) * quarter))
        .collect();
    let ratio = |a: f64, b: f64| (a / b).max(b / a);
    if quarters.windows(2).any(|w| ratio(w[0], w[1]) > 8.0) {
        Grid::FixFix {
            envelopes: 4,
            freq_res: false,
        }
    } else if ratio(quarters[0] + quarters[1], quarters[2] + quarters[3]) > 2.0 {
        Grid::FixFix {
            envelopes: 2,
            freq_res: true,
        }
    } else {
        Grid::FixFix {
            envelopes: 1,
            freq_res: true,
        }
    }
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

/// The quantized level and balance of each band of each envelope of a
/// coupled pair, from the energies of its channels `left` and `right`,
/// coupled at the decoder's scale.
fn coupled_values(left: &[Vec<f64>], right: &[Vec<f64>], amp_res: bool) -> [Vec<Vec<i32>>; 2] {
    let scaled = |e: &[Vec<f64>]| -> Vec<Vec<f64>> {
        (e.iter())
            .map(|e| e.iter().map(|&e| decoder_scale(e)).collect())
            .collect()
    };
    let [mean, ratio] = couple(&scaled(left), &scaled(right));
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

/// The noise floors of a channel, `Q` of each noise floor and band, its
/// band generated with the levels `modes`.
fn noise_floors(
    analysis: &ChannelAnalysis,
    channel: &Channel,
    modes: &[u8],
    grid: &Grid,
    bands: &BandTables,
) -> Vec<Vec<f64>> {
    noise::noise_floors(
        analysis,
        &channel.filtering.chirps(modes),
        &grid.noise_borders(),
        bands,
    )
}

/// A channel's energies of the envelopes of `grid`, its noise floors and
/// its sinusoids to add (none where `flat`), the levels `modes` of inverse
/// filtering applied: the energies of a band with a sinusoid made what
/// the decoder needs to give the band the original's (see
/// [`with_sinusoids`]).
fn estimate(
    channel: &Channel,
    analysis: &ChannelAnalysis,
    x: &[[Complex; 64]],
    modes: &[u8],
    grid: &Grid,
    bands: &BandTables,
    flat: bool,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<bool>) {
    let q = noise_floors(analysis, channel, modes, grid, bands);
    let harmonics = if flat {
        Vec::new()
    } else {
        let bw = channel.filtering.chirps(modes);
        noise::missing_tones(analysis, &bw, bands, &channel.harmonics)
    };
    let e = with_sinusoids(
        energies(&x[LEAD..], grid, bands),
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
/// It takes `grid` as `FIXFIX`, as [`choose_grid`] chooses every grid: of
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
    x: &[[Complex; 64]],
    grid: &Grid,
    header: &Header,
    bands: &BandTables,
    flat: bool,
) -> (ElementData, ChannelState) {
    let amp_res = header.amp_res && !grid.forces_fine_steps();
    let analysis = ChannelAnalysis::new(x, bands);
    let modes = noise::inverse_filtering(
        std::slice::from_ref(&analysis),
        &[&channel.filtering],
        bands,
    );
    let (e, q, harmonics) = estimate(channel, &analysis, x, &modes, grid, bands, flat);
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

/// The payload of a channel pair element, with or without coupling, of
/// the channels' `grids`: with coupling, that of the more envelopes,
/// which both channels share; without, each its own, but that a grid of
/// one envelope takes two where the other's is not of one and the header
/// is of 3.0 dB steps (see [`agree_on_amp_res`]). Its values are flat
/// where `flat` (see [`ElementEncoder::flat_bits`]).
#[allow(clippy::too_many_arguments)]
fn pair(
    channels: &[Channel],
    [left, right]: [&[[Complex; 64]]; 2],
    grids: [Grid; 2],
    header: &Header,
    bands: &BandTables,
    coupled: bool,
    continues: bool,
    flat: bool,
) -> (ElementData, [ChannelState; 2]) {
    let analyses = [
        ChannelAnalysis::new(left, bands),
        ChannelAnalysis::new(right, bands),
    ];
    let states = [&channels[0].filtering, &channels[1].filtering];
    if coupled {
        let [g0, g1] = grids;
        let grid = &if g1.envelopes() > g0.envelopes() {
            g1
        } else {
            g0
        };
        let amp_res = header.amp_res && !grid.forces_fine_steps();
        let modes = noise::inverse_filtering(&analyses, &states, bands);
        let (el, ql, hl) = estimate(&channels[0], &analyses[0], left, &modes, grid, bands, flat);
        let (er, qr, hr) = estimate(&channels[1], &analyses[1], right, &modes, grid, bands, flat);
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
        (ElementData::Coupled(grid.clone(), [c0, c1]), [s0, s1])
    } else {
        let grids = agree_on_amp_res(grids, header.amp_res);
        let amp_res = header.amp_res && !grids.iter().any(Grid::forces_fine_steps);
        let mut coded = (analyses.iter().zip(channels).zip([left, right]).zip(&grids)).map(
            |(((analysis, channel), x), grid)| {
                let modes = noise::inverse_filtering(
                    std::slice::from_ref(analysis),
                    &[&channel.filtering],
                    bands,
                );
                let (e, q, harmonics) = estimate(channel, analysis, x, &modes, grid, bands, flat);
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
            },
        );
        let (c0, s0) = coded.next().expect("left");
        let (c1, s1) = coded.next().expect("right");
        (ElementData::Independent(grids, [c0, c1]), [s0, s1])
    }
}

/// The grids of a pair without coupling, made to agree on whether they set
/// `bs_amp_res` to 0 (Table 4.74) where the header's `amp_res` is set:
/// where one is a `FIXFIX` frame of one envelope and the other is not, it
/// becomes one of two envelopes of the same resolution, which sets
/// nothing (see [`ElementData::amp_res`] for the ambiguity this avoids).
fn agree_on_amp_res(grids: [Grid; 2], header_amp_res: bool) -> [Grid; 2] {
    let [g0, g1] = grids;
    if !header_amp_res || g0.forces_fine_steps() == g1.forces_fine_steps() {
        return [g0, g1];
    }
    let two = |g: Grid| match g {
        Grid::FixFix {
            envelopes: 1,
            freq_res,
        } => Grid::FixFix {
            envelopes: 2,
            freq_res,
        },
        g => g,
    };
    [two(g0), two(g1)]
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
        // Energies at the encoder's scale whose levels are 1, 6 and 13
        // steps of 1.5 dB above the least sent.
        let least = 64.0 / decoder_scale(1.0);
        let left = vec![vec![
            2.0 * 1.6 * least,
            2.0 * 8.0 * least,
            2.0 * 90.0 * least,
        ]];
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

    /// A change of the band tables forgets the sinusoids of the frame
    /// before, and keeps the levels of inverse filtering; the same tables
    /// again, as each header repeats them, keep both.
    #[test]
    fn a_change_of_bands_forgets_the_sinusoids_before() {
        let mut encoder = ElementEncoder::new(ElementKind::Single);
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
            let mut encoder = ElementEncoder::new(ElementKind::Single);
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
}

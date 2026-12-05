// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The SBR encoder of an element (ISO/IEC 14496-3, 4.B.18.1, Figure
//! 4.B.15): each channel's analysis bank, from whose lower subbands the
//! downsampler makes the AAC core's input at half the sampling frequency,
//! and from whose subbands each frame's SBR payload is estimated.

use std::collections::VecDeque;

use chelys_core::__private::bitstream::BitWriter;

use super::bitstream::{
    ChannelData, ElementData, Grid, Header, RATE, TIME_SLOTS, write_extension_data,
};
use super::envelope::{
    self, DeltaCoding, coupled_energies, energies, quantize_balance, quantize_level,
    quantize_noise, quantize_noise_balance, quantize_noise_level, time_reference,
};
use super::frequency::BandTables;
use super::noise::{self, ChannelAnalysis, InverseFiltering, LEAD, WINDOW};
use super::qmf::{Analysis, Complex, DownsampledSynthesis};
use crate::channel_configuration::ElementKind;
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

/// The frames between those that carry an `sbr_header()`, so that a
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
}

impl ElementEncoder {
    pub fn new(kind: ElementKind) -> Self {
        Self {
            kind,
            channels: (0..kind.channels()).map(|_| Channel::new()).collect(),
            analyzed: 0,
            coupled: None,
        }
    }

    pub fn kind(&self) -> ElementKind {
        self.kind
    }

    /// Analyzes the next [`SUBBAND_SAMPLES`] of each channel in `input`,
    /// and appends to each channel's `core` the 32 samples at half the
    /// sampling frequency that its lower subbands, up to the SBR range's
    /// `kx`, give; all of them for a low frequency enhancement channel.
    pub fn push(&mut self, input: &[&[f64]], kx: usize, core: &mut [Vec<f64>]) {
        let kx = if self.kind == ElementKind::Lfe {
            32
        } else {
            kx
        };
        for ((channel, input), core) in self.channels.iter_mut().zip(input).zip(core) {
            let mut x = [Complex::default(); 64];
            let block: &[f64; 64] = (*input).try_into().expect("64 samples");
            channel.analysis.analyze(block, &mut x);
            let mut low = [Complex::default(); 32];
            low[..kx].copy_from_slice(&x[..kx]);
            let mut half = [0.0; 32];
            channel.downsampler.synthesize(&low, &mut half);
            core.extend_from_slice(&half);
            if self.kind != ElementKind::Lfe {
                channel.history.push_back(x);
            }
        }
        self.analyzed += 1;
    }

    /// Analyzes the next [`SUBBAND_SAMPLES`] of silence of each channel,
    /// for the frames to come only.
    pub fn push_silence(&mut self) {
        for channel in &mut self.channels {
            let mut x = [Complex::default(); 64];
            channel.analysis.analyze(&[0.0; 64], &mut x);
            if self.kind != ElementKind::Lfe {
                channel.history.push_back(x);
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
    /// is set: none for a low frequency enhancement channel.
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
    ) -> Option<SbrFill> {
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
        let grids: Vec<Grid> = windows.iter().map(|x| choose_grid(x, bands)).collect();
        let data = match &windows[..] {
            [x] => {
                let (data, state) = single(&self.channels[0], x, &grids[0], header, bands);
                state.apply(&mut self.channels[0]);
                data
            }
            [left, right] => {
                let mut best: Option<(ElementData, [ChannelState; 2], usize, bool)> = None;
                for coupled in [false, true] {
                    // Nothing is coded in time across a change of coupling,
                    // whose values mean other things.
                    let continues = self.coupled.is_none_or(|c| c == coupled);
                    let grids = [grids[0].clone(), grids[1].clone()];
                    let (data, states) = pair(
                        &self.channels,
                        [left, right],
                        grids,
                        header,
                        bands,
                        coupled,
                        continues,
                    );
                    let bits = payload_bits(header, send, &data);
                    if best.as_ref().is_none_or(|b| bits < b.2) {
                        best = Some((data, states, bits, coupled));
                    }
                }
                let (data, [s0, s1], _, coupled) = best.expect("two candidates");
                s0.apply(&mut self.channels[0]);
                s1.apply(&mut self.channels[1]);
                self.coupled = Some(coupled);
                data
            }
            _ => unreachable!("an element of one or two channels"),
        };
        debug_assert!(data.fits(bands));
        // Drop the subband samples that no later frame reaches.
        let keep_from = window_start(n + 1);
        for channel in &mut self.channels {
            let first = self.analyzed - channel.history.len() as i64;
            let drop = (keep_from - first).clamp(0, channel.history.len() as i64);
            channel.history.drain(..drop as usize);
        }
        let mut w = BitWriter::new();
        write_extension_data(&mut w, send.then_some(header), header.amp_res, &data);
        let len = w.bit_len();
        Some(SbrFill::new(w.into_bytes(), len))
    }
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
    write_extension_data(&mut w, send.then_some(header), header.amp_res, data);
    w.bit_len()
}

/// What a decoder holds of a channel after a frame.
struct ChannelState {
    envelope: (Vec<i32>, bool),
    noise: Vec<i32>,
    modes: Vec<u8>,
}

impl ChannelState {
    fn apply(self, channel: &mut Channel) {
        channel.envelope = Some(self.envelope);
        channel.noise = Some(self.noise);
        channel.filtering.update(&self.modes);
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
    };
    (
        ChannelData {
            df_env,
            df_noise,
            invf: modes,
            envelopes: sent_env,
            noise: sent_noise,
            add_harmonic: None,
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

/// The payload of a single channel element.
fn single(
    channel: &Channel,
    x: &[[Complex; 64]],
    grid: &Grid,
    header: &Header,
    bands: &BandTables,
) -> (ElementData, ChannelState) {
    let amp_res = header.amp_res && !grid.forces_fine_steps();
    let envelopes = (energies(&x[LEAD..], grid, bands).iter())
        .map(|e| {
            e.iter()
                .map(|&e| quantize_level(decoder_scale(e), amp_res))
                .collect()
        })
        .collect();
    let analysis = ChannelAnalysis::new(x, bands);
    let modes = noise::inverse_filtering(
        std::slice::from_ref(&analysis),
        &[&channel.filtering],
        bands,
    );
    let noise = (noise_floors(&analysis, channel, &modes, grid, bands).iter())
        .map(|q| q.iter().map(|&q| quantize_noise(q)).collect())
        .collect();
    let (data, state) = code_channel(
        channel,
        true,
        grid,
        bands,
        envelopes,
        noise,
        &DeltaCoding::envelope(false, amp_res),
        &DeltaCoding::noise(false),
        modes,
    );
    (ElementData::Single(grid.clone(), data), state)
}

/// The payload of a channel pair element, with or without coupling, of
/// the channels' `grids`: with coupling, that of the more envelopes,
/// which both channels share.
fn pair(
    channels: &[Channel],
    [left, right]: [&[[Complex; 64]]; 2],
    grids: [Grid; 2],
    header: &Header,
    bands: &BandTables,
    coupled: bool,
    continues: bool,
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
        let [mean, ratio] = coupled_energies(&left[LEAD..], &right[LEAD..], grid, bands);
        let level = (mean.iter())
            .map(|e| {
                e.iter()
                    .map(|&e| quantize_level(decoder_scale(e), amp_res))
                    .collect()
            })
            .collect();
        let balance = (ratio.iter())
            .map(|e| e.iter().map(|&r| quantize_balance(r, amp_res)).collect())
            .collect();
        let q = [
            noise_floors(&analyses[0], &channels[0], &modes, grid, bands),
            noise_floors(&analyses[1], &channels[1], &modes, grid, bands),
        ];
        let noise_level = (q[0].iter().zip(&q[1]))
            .map(|(l, r)| {
                l.iter()
                    .zip(r)
                    .map(|(&l, &r)| quantize_noise_level(l, r))
                    .collect()
            })
            .collect();
        let noise_balance = (q[0].iter().zip(&q[1]))
            .map(|(l, r)| {
                l.iter()
                    .zip(r)
                    .map(|(&l, &r)| quantize_noise_balance(l, r))
                    .collect()
            })
            .collect();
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
        );
        // The second channel sends no levels of its own.
        c1.invf = Vec::new();
        (ElementData::Coupled(grid.clone(), [c0, c1]), [s0, s1])
    } else {
        let amp_res = header.amp_res && !grids.iter().any(Grid::forces_fine_steps);
        let mut coded = (analyses.iter().zip(channels).zip([left, right]).zip(&grids)).map(
            |(((analysis, channel), x), grid)| {
                let envelopes = (energies(&x[LEAD..], grid, bands).iter())
                    .map(|e| {
                        e.iter()
                            .map(|&e| quantize_level(decoder_scale(e), amp_res))
                            .collect()
                    })
                    .collect();
                let modes = noise::inverse_filtering(
                    std::slice::from_ref(analysis),
                    &[&channel.filtering],
                    bands,
                );
                let noise = (noise_floors(analysis, channel, &modes, grid, bands).iter())
                    .map(|q| q.iter().map(|&q| quantize_noise(q)).collect())
                    .collect();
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
                )
            },
        );
        let (c0, s0) = coded.next().expect("left");
        let (c1, s1) = coded.next().expect("right");
        (ElementData::Independent(grids, [c0, c1]), [s0, s1])
    }
}

// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The parametric stereo encoder (ISO/IEC 14496-3, 8.C.6): the mono
//! signal of a pair of channels, which HE-AAC codes, and each frame's
//! stereo parameters, from the hybrid subband samples of the pair.

use std::collections::VecDeque;

use super::bitstream::{Config, Envelope, PsData};
use super::hybrid::{FILTER_DELAY, Hybrid};
use super::tables::{ICC_DF, ICC_DT, ICC_GRID, IID_GRID, IID_GRID_FINE, STEREO_BANDS_20};
use crate::sbr::encoder::{FRAME_OFFSET, FRAME_SUBBAND_SAMPLES};
use crate::sbr::qmf::{Analysis, Complex};

/// The small value added to each excitation, which prevents a division by
/// zero (8.C.6.2): `1e-10`, at the decoder's scale. Silence then has an IID
/// of 0 dB and an ICC of 1.
const EPSILON: f64 = 1e-10;

/// The subband samples over which the downmix's energies are smoothed:
/// the time constant of their one-pole smoothing (see [`Encoder::push`]).
const DOWNMIX_SMOOTHING: f64 = 8.0;

/// The most the downmix is raised, 6 dB (see [`Encoder::push`]).
const DOWNMIX_MOST_GAIN: f64 = 2.0;

/// The parametric stereo encoder of a stream: each channel's analysis bank,
/// its subband samples kept for the frames still to be estimated, and the
/// parameters a decoder holds from the frame before.
pub struct Encoder {
    config: Config,
    /// The envelopes of each frame: 1, 2 or 4.
    envelopes: usize,
    analyses: [Analysis; 2],
    hybrid: Hybrid,
    /// The subband samples of each channel from the encoder's `first` on.
    history: [VecDeque<[Complex; 64]>; 2],
    analyzed: i64,
    /// The IID and ICC indices of the last envelope sent, as a decoder
    /// holds them, where the next frame may code its parameters in time
    /// from them.
    last: Option<(Vec<i32>, Vec<i32>)>,
    /// Each subband's smoothed energies of the pair, `|L|^2 + |R|^2`, and
    /// of twice the mono signal's, `2 * |(L + R) / 2|^2`.
    downmix: [[f64; 64]; 2],
}

impl Encoder {
    /// An encoder of `envelopes` envelopes a frame, in `config`.
    ///
    /// # Panics
    ///
    /// If `config` is not of the [baseline](Config::is_baseline) or
    /// `envelopes` not 1, 2 or 4: a caller's error.
    pub fn new(config: Config, envelopes: usize) -> Self {
        assert!(config.is_baseline(), "a configuration of the baseline");
        assert!(matches!(envelopes, 1 | 2 | 4), "1, 2 or 4 envelopes");
        Self {
            config,
            envelopes,
            analyses: [Analysis::new(), Analysis::new()],
            hybrid: Hybrid::new(),
            history: [VecDeque::new(), VecDeque::new()],
            analyzed: 0,
            last: None,
            downmix: [[0.0; 64]; 2],
        }
    }

    /// The configuration its headers send.
    pub fn config(&self) -> Config {
        self.config
    }

    /// Analyzes the next 64 samples of the left and right channels, and
    /// gives the subband sample of the mono signal: of `M = (L + R) / 2`
    /// (8.C.6.1), the analysis being linear, each subband raised by the
    /// fourth root of the ratio of the pair's energy to twice the mono
    /// signal's, each smoothed over [`DOWNMIX_SMOOTHING`] subband samples,
    /// by at most [`DOWNMIX_MOST_GAIN`].
    ///
    /// Spec reading: the mono signal departs from 8.C.6.1's. A decoder
    /// gives the pair twice the mono signal's energy (8.6.5.6.2, procedure
    /// Ra), which `(L + R) / 2` has only where the channels are alike: it
    /// loses up to 3 dB of a pair of independent channels. Raising each
    /// subband by the square root of the ratio would keep the pair's
    /// energy; by its fourth root, half of that in dB, the decoder gives
    /// back half of the loss.
    //
    // Graded with PEAQ (black box, the tuning set of 51 tracks, stereo at
    // 44.1 kHz): the fourth root gained 0.016 at 24 kbit/s and 0.026 at 32,
    // in the noise measures (AvgModDiff1, RmsNoiseLoud), in every category
    // on average; the square root gained nothing (-0.003, -0.018), the
    // louder signal costing the core what it gained them.
    pub fn push(&mut self, left: &[f64; 64], right: &[f64; 64]) -> [Complex; 64] {
        let mut x = [[Complex::default(); 64]; 2];
        self.analyses[0].analyze(left, &mut x[0]);
        self.analyses[1].analyze(right, &mut x[1]);
        let a = (-1.0 / DOWNMIX_SMOOTHING).exp();
        let m = std::array::from_fn(|k| {
            let m = Complex {
                re: 0.5 * (x[0][k].re + x[1][k].re),
                im: 0.5 * (x[0][k].im + x[1][k].im),
            };
            let [pair, mono] = &mut self.downmix;
            pair[k] = a * pair[k] + (1.0 - a) * (x[0][k].norm_sqr() + x[1][k].norm_sqr());
            mono[k] = a * mono[k] + (1.0 - a) * 2.0 * m.norm_sqr();
            // A ratio of silence over silence, NaN, raises nothing.
            let ratio = pair[k] / mono[k];
            let gain = if ratio.is_nan() {
                1.0
            } else {
                ratio.powf(0.25).clamp(1.0, DOWNMIX_MOST_GAIN)
            };
            Complex {
                re: gain * m.re,
                im: gain * m.im,
            }
        });
        for (history, x) in self.history.iter_mut().zip(x) {
            history.push_back(x);
        }
        self.analyzed += 1;
        m
    }

    /// The samples of each region of a frame, between parameter positions:
    /// `numQMFSlots / num_env` (8.6.5.6.2).
    fn region(&self) -> i64 {
        (FRAME_SUBBAND_SAMPLES / self.envelopes) as i64
    }

    /// The encoder's subband sample of frame `n`'s subband sample 0: that
    /// to which the decoder applies the frame's first parameters, as it
    /// applies SBR's envelopes.
    fn frame_start(n: u64) -> i64 {
        FRAME_SUBBAND_SAMPLES as i64 * n as i64 + FRAME_OFFSET
    }

    /// The first and one past the last of the encoder's subband samples
    /// that frame `n`'s parameters are estimated from.
    fn span(&self, n: u64) -> (i64, i64) {
        let half = self.region() / 2;
        let start = Self::frame_start(n);
        (
            start + half - FILTER_DELAY as i64,
            start + FRAME_SUBBAND_SAMPLES as i64 + half + FILTER_DELAY as i64,
        )
    }

    /// Whether frame `n` can be estimated from the subband samples
    /// analyzed.
    pub fn ready(&self, n: u64) -> bool {
        self.analyzed >= self.span(n).1
    }

    /// The `ps_data()` of frame `n`, the next, with a header where
    /// `header`; to be [sent](Self::sent) or replaced.
    ///
    /// Spec gap: 8.C.6.2 estimates the parameters of a position `n'` from
    /// `L` subband samples about it, and leaves `L` open. The positions are
    /// those of fixed borders, the last subband sample of each region
    /// (8.6.5.6.2); `L` is a region's length, so that the segments tile the
    /// frames, each centred on the position whose parameters the decoder
    /// interpolates from, from the segment's subband samples `n' - L / 2 +
    /// 1` to `n' + L / 2` (8.C.6.2).
    ///
    /// Spec gap: 8.C.6.2 gives the parameters, not their coding. Each
    /// envelope's IID and ICC are coded in time or in frequency, whichever
    /// takes fewer bits; in time neither in a frame with a header, so that
    /// a decoder may start with it (8.6.6.2), nor after a frame that held
    /// them.
    ///
    /// # Panics
    ///
    /// If the frame is not [ready](Self::ready).
    pub fn estimate(&self, n: u64, header: bool) -> PsData {
        assert!(self.ready(n), "frame {n} before its subband samples");
        let (first, end) = self.span(n);
        let windows: Vec<Vec<[Complex; 64]>> = (self.history.iter())
            .map(|h| {
                let have = self.analyzed - h.len() as i64;
                (first..end)
                    .map(|j| {
                        if j < have {
                            [Complex::default(); 64]
                        } else {
                            h[(j - have) as usize]
                        }
                    })
                    .collect()
            })
            .collect();
        let region = self.region() as usize;
        let mut iid = Vec::with_capacity(self.envelopes);
        let mut icc = Vec::with_capacity(self.envelopes);
        let mut before = if header { None } else { self.last.clone() };
        let (iid_tables, icc_tables) = (self.config.iid_tables(), (ICC_DF, ICC_DT));
        for e in 0..self.envelopes {
            // Window index FILTER_DELAY is the segment's first subband
            // sample, n' - L / 2 + 1 = e * L + L / 2.
            let at = FILTER_DELAY + e * region;
            let (l, r) = (&windows[0], &windows[1]);
            let excitations = self.excitations(l, r, at, region);
            let (iid_now, icc_now) = self.quantize(&excitations);
            let coded = |indices: &[i32], before: Option<&[i32]>, tables| {
                let df = Envelope::of(indices, None, false);
                match before {
                    Some(b) if !header => {
                        let dt = Envelope::of(indices, Some(b), true);
                        if dt.bits(tables) < df.bits(tables) {
                            dt
                        } else {
                            df
                        }
                    }
                    _ => df,
                }
            };
            iid.push(coded(
                &iid_now,
                before.as_ref().map(|b| b.0.as_slice()),
                iid_tables,
            ));
            icc.push(coded(
                &icc_now,
                before.as_ref().map(|b| b.1.as_slice()),
                icc_tables,
            ));
            before = Some((iid_now, icc_now));
        }
        PsData {
            config: self.config,
            header,
            iid,
            icc,
        }
    }

    /// The excitations `e_l`, `e_r` and `e_R` of each of the 20 stereo
    /// bands (8.C.6.2, Table 8.C.2) over the `len` hybrid subband samples
    /// of the channels' subband samples `l` and `r` from `at`, at the
    /// decoder's scale.
    fn excitations(
        &self,
        l: &[[Complex; 64]],
        r: &[[Complex; 64]],
        at: usize,
        len: usize,
    ) -> [(f64, f64, Complex); 20] {
        let mut e = [(0.0, 0.0, Complex::default()); 20];
        for i in at..at + len {
            let (hl, hr) = (self.hybrid.analyze(l, i), self.hybrid.analyze(r, i));
            for (e, &(k0, k1)) in e.iter_mut().zip(&STEREO_BANDS_20) {
                for k in k0..=k1 {
                    let (a, b) = (hl[k], hr[k]);
                    e.0 += a.norm_sqr();
                    e.1 += b.norm_sqr();
                    // a * conj(b)
                    e.2.re += a.re * b.re + a.im * b.im;
                    e.2.im += a.im * b.re - a.re * b.im;
                }
            }
        }
        let scale = crate::filterbank::PCM_SCALE * crate::filterbank::PCM_SCALE;
        e.map(|(l, r, x)| {
            (
                l * scale + EPSILON,
                r * scale + EPSILON,
                Complex {
                    re: x.re * scale + EPSILON,
                    im: x.im * scale,
                },
            )
        })
    }

    /// The IID and ICC indices of the 20 stereo bands' `excitations`, in
    /// the configuration's bands: 10 stereo bands each the sum of two of 20
    /// (Table 8.45). IID quantized to the nearest of its grid in dB
    /// (8.C.6.3), ICC to the nearest of its grid (8.C.6.4).
    fn quantize(&self, excitations: &[(f64, f64, Complex); 20]) -> (Vec<i32>, Vec<i32>) {
        let merged = |bands: usize| -> Vec<(f64, f64, Complex)> {
            let step = 20 / bands;
            (excitations.chunks(step))
                .map(|c| {
                    c.iter()
                        .fold((0.0, 0.0, Complex::default()), |(l, r, x), e| {
                            (
                                l + e.0,
                                r + e.1,
                                Complex {
                                    re: x.re + e.2.re,
                                    im: x.im + e.2.im,
                                },
                            )
                        })
                })
                .collect()
        };
        let grid: &[f64] = if self.config.fine() {
            &IID_GRID_FINE
        } else {
            &IID_GRID
        };
        let lav = self.config.iid_lav();
        let iid = (merged(self.config.iid_bands()).iter())
            .map(|&(l, r, _)| nearest(grid, 10.0 * (l / r).log10()) as i32 - lav)
            .collect();
        let icc = (merged(self.config.icc_bands()).iter())
            .map(|&(l, r, x)| nearest(&ICC_GRID, x.norm_sqr().sqrt() / (l * r).sqrt()) as i32)
            .collect();
        (iid, icc)
    }

    /// Takes `data` as frame `n`'s, sent: what a decoder holds after it.
    /// Drops the subband samples no later frame reaches.
    pub fn sent(&mut self, n: u64, data: &PsData) {
        if data.iid.is_empty() {
            self.last = None;
        } else {
            let mut before = if data.header { None } else { self.last.take() };
            for (iid, icc) in data.iid.iter().zip(&data.icc) {
                let iid = iid.indices(
                    before
                        .as_ref()
                        .map(|b: &(Vec<i32>, Vec<i32>)| b.0.as_slice()),
                );
                let icc = icc.indices(before.as_ref().map(|b| b.1.as_slice()));
                before = Some((iid, icc));
            }
            self.last = before;
        }
        let keep_from = self.span(n + 1).0;
        for history in &mut self.history {
            let first = self.analyzed - history.len() as i64;
            let drop = (keep_from - first).clamp(0, history.len() as i64);
            history.drain(..drop as usize);
        }
    }
}

/// The index of the value of `grid` nearest `x`, the first of two as near.
fn nearest(grid: &[f64], x: f64) -> usize {
    (0..grid.len())
        .min_by(|&a, &b| (grid[a] - x).abs().total_cmp(&(grid[b] - x).abs()))
        .expect("a grid")
}

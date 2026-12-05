// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The levels of inverse filtering and the noise floors of a frame (ISO/IEC
//! 14496-3, 4.B.18.5): how far the decoder's HF generator is to whiten the
//! patched low band in each noise band, and how much noise it is to add,
//! so that each band of the reconstruction is about as tonal as the
//! original's.
//!
//! 4.B.18.5 says what is compared, "the tonality of the original and the
//! tonality that will be attained after the HF generator in the decoder",
//! and that the noise floor is "the ratio between the energy of the noise
//! that should be added to a particular frequency band, in order to obtain
//! a similar tonal to noise ratio to that of the original signal, and the
//! energy of the HF generated signal", but not how tonality is measured,
//! nor how the comparison maps to the levels.
//!
//! Spec gap: tonality is measured as the decoder's inverse filtering
//! measures it, by the gain of a second-order linear prediction of each
//! subband (4.6.18.6.2), over a band's subbands, their energy over the
//! energy of the prediction's residual. As the QMF bank's subbands are
//! oversampled by two, noise of a flat spectrum is predicted with a gain
//! of about [`NOISE_GAIN`] in them, from the shape of the subbands'
//! passbands; a gain of `G` is therefore taken as a tone `G / NOISE_GAIN -
//! 1` times as strong as the noise beside it, none below. The decoder's HF
//! generator is simulated on the encoder's own subbands below `kx`, for
//! each level of inverse filtering, with the chirp factors that the
//! decoder would derive from the levels sent before. The level chosen in
//! each noise band is the one whose generated band's gain is nearest to
//! the original's, a gain short of the original's counting twice as far
//! as one beyond it, since added noise can lower tonality but not raise
//! it; a stronger level only where it is nearer by a margin. The noise
//! floor of each band is then what brings the generated band's tone to
//! the original's ratio to noise: with tones `t` and `t_o` as strong as
//! the noise beside them, `(t / t_o - 1) / (1 + t)`, and none where `t` is
//! below `t_o`; tones weaker than `LEAST_TONE` are taken as that strong.

use super::bitstream::RATE;
use super::frequency::BandTables;
use super::qmf::Complex;

/// The subband samples before a frame's first that a frame's analysis
/// starts from: the decoder's linear prediction reaches 2 back, `tHFAdj`
/// (4.6.18.6.2).
pub const LEAD: usize = 2;

/// The subband samples of a frame's analysis, from [`LEAD`] before its
/// first: enough for a frame whose last border is 3 time slots past its
/// end, the most of `bs_var_bord_1`.
pub const WINDOW: usize = LEAD + RATE * (16 + 3);

/// How much nearer, in the logarithm of `1 +` the tone, a stronger level
/// of inverse filtering must bring the generated band to the original's
/// to be chosen over a weaker one, so that noise in the estimates does not
/// choose it.
const NEARER: f64 = 0.1;

/// The weakest tone, as strong as the noise beside it times the value,
/// that the noise floors keep: a weaker one in the original, as noise in
/// the estimates gives noise, is taken as this strong, so that the noise
/// floor is finite, and one no stronger in the generated band needs no
/// noise added.
const LEAST_TONE: f64 = 0.25;

/// `εInv` (4.6.18.6.2).
const EPS_INV: f64 = 1e-6;

/// `newBw` (Table 4.194), by the level of the frame before and this
/// frame's.
fn new_bw(previous: u8, mode: u8) -> f64 {
    match (previous, mode) {
        (0, 0) => 0.0,
        (0, 1) => 0.6,
        (1, 0) => 0.6,
        (_, 0) => 0.0,
        (_, 1) => 0.75,
        (_, 2) => 0.9,
        _ => 0.98,
    }
}

/// `bwArray` of a noise band from `newBw` and `bwArray'` (4.6.18.6.2).
fn chirp(new_bw: f64, previous: f64) -> f64 {
    let temp = if new_bw < previous {
        0.75 * new_bw + 0.25 * previous
    } else {
        0.90625 * new_bw + 0.09375 * previous
    };
    if temp < 0.015625 { 0.0 } else { temp }
}

/// What a decoder holds of a channel's inverse filtering from the frame
/// before: `bs_invf_mode'` and `bwArray'` of each noise band, zero before
/// the first frame (4.6.18.6.2).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InverseFiltering {
    modes: Vec<u8>,
    chirps: Vec<f64>,
}

impl InverseFiltering {
    /// The chirp factor a decoder takes for noise band `band` where the
    /// frame sends `mode`.
    fn chirp(&self, band: usize, mode: u8) -> f64 {
        let previous_mode = self.modes.get(band).copied().unwrap_or(0);
        let previous = self.chirps.get(band).copied().unwrap_or(0.0);
        chirp(new_bw(previous_mode, mode), previous)
    }

    /// The chirp factors a decoder takes for the levels `modes`.
    pub fn chirps(&self, modes: &[u8]) -> Vec<f64> {
        (modes.iter().enumerate())
            .map(|(band, &mode)| self.chirp(band, mode))
            .collect()
    }

    /// Takes the frame's levels, sent, as a decoder does.
    pub fn update(&mut self, modes: &[u8]) {
        self.chirps = self.chirps(modes);
        self.modes = modes.to_vec();
    }
}

/// The coefficients `α0` and `α1` of the decoder's linear prediction
/// (4.6.18.6.2), from the covariances of `x` over `n` from 2 on: `x[n]`
/// against `x[n - i]` and `x[n - j]`.
fn prediction(x: &[Complex]) -> (Complex, Complex) {
    let mut phi = [[Complex::default(); 3]; 3];
    for n in 2..x.len() {
        for i in 0..3 {
            for j in 1..3 {
                phi[i][j] = add(phi[i][j], mul(x[n - i], conj(x[n - j])));
            }
        }
    }
    let d = phi[2][2].re * phi[1][1].re - phi[1][2].norm_sqr() / (1.0 + EPS_INV);
    let a1 = if d != 0.0 {
        scale(
            sub(mul(phi[0][1], phi[1][2]), mul(phi[0][2], phi[1][1])),
            1.0 / d,
        )
    } else {
        Complex::default()
    };
    let a0 = if phi[1][1].re != 0.0 {
        scale(
            add(phi[0][1], mul(a1, conj(phi[1][2]))),
            -1.0 / phi[1][1].re,
        )
    } else {
        Complex::default()
    };
    if a0.norm_sqr() >= 16.0 || a1.norm_sqr() >= 16.0 {
        (Complex::default(), Complex::default())
    } else {
        (a0, a1)
    }
}

/// The energy of `x` from its third sample on, and that of the residual of
/// its second-order linear prediction there (see [`prediction`]).
fn prediction_energies(x: &[Complex]) -> (f64, f64) {
    if x.len() < 3 {
        return (0.0, 0.0);
    }
    let (a0, a1) = prediction(x);
    let mut energy = 0.0;
    let mut residual = 0.0;
    for n in 2..x.len() {
        energy += x[n].norm_sqr();
        residual += add(x[n], add(mul(a0, x[n - 1]), mul(a1, x[n - 2]))).norm_sqr();
    }
    (energy, residual)
}

fn add(a: Complex, b: Complex) -> Complex {
    Complex {
        re: a.re + b.re,
        im: a.im + b.im,
    }
}

fn sub(a: Complex, b: Complex) -> Complex {
    Complex {
        re: a.re - b.re,
        im: a.im - b.im,
    }
}

fn mul(a: Complex, b: Complex) -> Complex {
    Complex {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

fn conj(a: Complex) -> Complex {
    Complex {
        re: a.re,
        im: -a.im,
    }
}

fn scale(a: Complex, s: f64) -> Complex {
    Complex {
        re: a.re * s,
        im: a.im * s,
    }
}

/// The gain of the second-order linear prediction of noise of a flat
/// spectrum in the QMF bank's subbands (see
/// `noise_is_predicted_with_the_gain_of_the_subbands_shape`).
pub const NOISE_GAIN: f64 = 2.0;

/// The tone of a gain of linear prediction `energy / residual`, as strong
/// as the noise beside it times the result (see the module's spec gap).
fn tone(energy: f64, residual: f64) -> f64 {
    if residual <= 0.0 {
        return if energy > 0.0 { 1e6 } else { 0.0 };
    }
    (energy / residual / NOISE_GAIN - 1.0).max(0.0)
}

/// The analysis of a channel's frame for its inverse filtering and noise
/// floors.
pub struct ChannelAnalysis<'a> {
    /// The frame's subband samples, from [`LEAD`] before its first, of
    /// [`WINDOW`] at least.
    x: &'a [[Complex; 64]],
    /// `α0` and `α1` of each subband below `kx`, as a decoder would find
    /// them over the frame.
    alphas: Vec<(Complex, Complex)>,
    /// For each subband of the SBR range, from `kx`, the subband below
    /// `kx` that the decoder patches to it, if any.
    sources: Vec<Option<usize>>,
}

impl<'a> ChannelAnalysis<'a> {
    pub fn new(x: &'a [[Complex; 64]], bands: &BandTables) -> Self {
        assert!(x.len() >= WINDOW, "{} subband samples", x.len());
        let kx = bands.kx();
        // The decoder's covariances run over numTimeSlots * RATE + 6
        // samples of X_Low from tHFAdj before the frame (4.6.18.6.2).
        let span = 16 * RATE + 6 + LEAD;
        let alphas = (0..kx)
            .map(|p| {
                let s: Vec<Complex> = x[..span.min(x.len())].iter().map(|row| row[p]).collect();
                prediction(&s)
            })
            .collect();
        let mut sources = vec![None; bands.m()];
        let mut k = 0;
        for patch in &bands.patches {
            for x in 0..patch.len {
                if let Some(s) = sources.get_mut(k) {
                    *s = Some(patch.source + x);
                }
                k += 1;
            }
        }
        Self { x, alphas, sources }
    }

    /// The subband `k` of the SBR range as the decoder's HF generator
    /// makes it with the chirp factor `bw`, from the frame's subband
    /// sample `from` (or [`LEAD`] earlier, as far as the low band reaches)
    /// to `to` (4.6.18.6.3).
    fn generated(&self, k: usize, bw: f64, from: usize, to: usize) -> Vec<Complex> {
        let Some(p) = self.sources[k] else {
            return Vec::new();
        };
        let (a0, a1) = self.alphas[p];
        let (a0, a1) = (scale(a0, bw), scale(a1, bw * bw));
        // The low band's sample at the frame's subband sample l is x[l +
        // LEAD], back to l = -LEAD.
        let s = |l: usize| self.x[l][p];
        (from.max(LEAD)..to + LEAD)
            .map(|i| add(s(i), add(mul(a0, s(i - 1)), mul(a1, s(i - 2)))))
            .collect()
    }

    /// The energies of the original's subband `k` of the SBR range from
    /// the frame's subband sample `from` to `to`, and of its prediction's
    /// residual.
    fn original(&self, kx: usize, k: usize, from: usize, to: usize) -> (f64, f64) {
        let s: Vec<Complex> = self.x[from..to + LEAD]
            .iter()
            .map(|row| row[kx + k])
            .collect();
        prediction_energies(&s)
    }
}

/// The tones of the original and of the generated band, each as strong as
/// the noise beside it times the value, of noise band `band` of the
/// channels from the frame's subband sample `from` to `to`, the band
/// generated with the chirp factor of each channel in `bw`.
fn tones(
    channels: &[ChannelAnalysis],
    bands: &BandTables,
    band: usize,
    bw: &[f64],
    from: usize,
    to: usize,
) -> (f64, f64) {
    let kx = bands.kx();
    let (mut original, mut generated) = ((0.0, 0.0), (0.0, 0.0));
    for (channel, &bw) in channels.iter().zip(bw) {
        for k in bands.noise[band] - kx..bands.noise[band + 1] - kx {
            let (e, r) = channel.original(kx, k, from, to);
            original = (original.0 + e, original.1 + r);
            let (e, r) = prediction_energies(&channel.generated(k, bw, from, to));
            generated = (generated.0 + e, generated.1 + r);
        }
    }
    (tone(original.0, original.1), tone(generated.0, generated.1))
}

/// The levels of inverse filtering of the noise bands of `channels`, sent
/// once for them all (as a coupled pair's are), each channel's decoder
/// holding `states` from the frame before.
pub fn inverse_filtering(
    channels: &[ChannelAnalysis],
    states: &[&InverseFiltering],
    bands: &BandTables,
) -> Vec<u8> {
    let frame = RATE * 16;
    (0..bands.n_q())
        .map(|band| {
            let mut best = (f64::INFINITY, 0);
            for mode in 0..4 {
                let bw: Vec<f64> = states.iter().map(|s| s.chirp(band, mode)).collect();
                let (original, generated) = tones(channels, bands, band, &bw, 0, frame);
                let (o, g) = ((1.0 + original).ln(), (1.0 + generated).ln());
                let distance = if g >= o { g - o } else { 2.0 * (o - g) };
                // The weakest of levels about as near.
                if distance < best.0 - NEARER {
                    best = (distance, mode);
                }
            }
            best.1
        })
        .collect()
}

/// The noise floor scalefactor `Q` of each noise band of a channel in each
/// noise floor between `borders` (`tQ`, in time slots), its band generated
/// with the chirp factors `bw` (see the module's spec gap).
pub fn noise_floors(
    channel: &ChannelAnalysis,
    bw: &[f64],
    borders: &[usize],
    bands: &BandTables,
) -> Vec<Vec<f64>> {
    let channels = std::slice::from_ref(channel);
    borders
        .windows(2)
        .map(|segment| {
            let (from, to) = (RATE * segment[0], RATE * segment[1]);
            (0..bands.n_q())
                .map(|band| {
                    let (original, generated) =
                        tones(channels, bands, band, &bw[band..=band], from, to);
                    let original = original.max(LEAST_TONE);
                    if generated <= original {
                        0.0
                    } else {
                        (generated / original - 1.0) / (1.0 + generated)
                    }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;
    use crate::sbr::frequency::BandParameters;
    use crate::sbr::qmf::Analysis;

    fn tables() -> BandTables {
        BandTables::new(
            44_100,
            BandParameters {
                start_freq: 5,
                stop_freq: 9,
                freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
                alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
                xover_band: 0,
                noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
            },
        )
        .unwrap()
    }

    fn analyze(input: &[f64]) -> Vec<[Complex; 64]> {
        let mut analysis = Analysis::new();
        input
            .chunks_exact(64)
            .map(|block| {
                let mut x = [Complex::default(); 64];
                analysis.analyze(block.try_into().unwrap(), &mut x);
                x
            })
            .collect()
    }

    /// A pseudo-random sequence in [-1, 1).
    fn noise(len: usize, seed: u32) -> Vec<f64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9) ^ 0x1234_5678;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f64::from(state) / f64::from(u32::MAX) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn chirps_follow_table_4_194() {
        let mut state = InverseFiltering::default();
        assert_eq!(
            state.chirps(&[0, 1, 2, 3]),
            [0.0, 0.6 * 0.90625, 0.9 * 0.90625, 0.98 * 0.90625]
        );
        state.update(&[3]);
        // Strong after strong: 0.98, smoothed from below.
        let bw = state.chirps(&[3])[0];
        assert!((bw - (0.90625 * 0.98 + 0.09375 * 0.98 * 0.90625)).abs() < 1e-12);
    }

    /// Noise of a flat spectrum is predicted with a gain of about
    /// NOISE_GAIN in every subband, over a frame's subband samples.
    #[test]
    fn noise_is_predicted_with_the_gain_of_the_subbands_shape() {
        let x = analyze(&noise(64 * 4000, 1));
        let (mut energy, mut residual) = (0.0, 0.0);
        for k in 1..63 {
            for frame in x[20..].chunks_exact(WINDOW) {
                let s: Vec<Complex> = frame.iter().map(|row| row[k]).collect();
                let (e, r) = prediction_energies(&s);
                energy += e;
                residual += r;
            }
        }
        let gain = energy / residual;
        assert!((gain / NOISE_GAIN - 1.0).abs() < 0.05, "{gain}");
    }

    /// The levels and noise floors of a frame whose subbands below `kx`
    /// are `low` and above it `high`.
    fn estimate(low: &[f64], high: &[f64], t: &BandTables) -> (Vec<u8>, Vec<f64>) {
        let (low, mut x) = (analyze(low), analyze(high));
        for (row, low) in x.iter_mut().zip(&low) {
            row[..t.kx()].copy_from_slice(&low[..t.kx()]);
        }
        let frame = &x[20..20 + WINDOW];
        let channel = ChannelAnalysis::new(frame, t);
        let state = InverseFiltering::default();
        let modes = inverse_filtering(std::slice::from_ref(&channel), &[&state], t);
        let q = noise_floors(&channel, &state.chirps(&modes), &[0, 16], t);
        (modes, q[0].clone())
    }

    /// Tones at the centre of each subband, and a little noise.
    fn tones_and_noise(len: usize) -> Vec<f64> {
        let white = noise(len, 2);
        (0..len)
            .map(|n| {
                let tones: f64 = (1..40)
                    .map(|k| (TAU * (k as f64 + 0.5) / 128.0 * n as f64).sin())
                    .sum();
                tones + 0.1 * white[n]
            })
            .collect()
    }

    /// Noise patched up where the original is noise needs no inverse
    /// filtering, and little noise added; tones patched up where it is
    /// noise need inverse filtering; and tones where it is tones, neither.
    #[test]
    fn levels_and_noise_floors_follow_tonality() {
        let t = tables();
        let len = 64 * 64;
        let (white, tonal) = (noise(len, 7), tones_and_noise(len));
        let (modes, q) = estimate(&white, &noise(len, 8), &t);
        assert!(modes.iter().all(|&m| m == 0), "{modes:?}");
        assert!(q.iter().all(|&q| q < 0.5), "{q:?}");
        let (modes, _) = estimate(&tonal, &white, &t);
        assert!(modes.iter().all(|&m| m >= 2), "{modes:?}");
        let (modes, q) = estimate(&tonal, &tonal, &t);
        assert!(modes.iter().all(|&m| m == 0), "{modes:?}");
        assert!(q.iter().all(|&q| q < 0.1), "{q:?}");
    }
}

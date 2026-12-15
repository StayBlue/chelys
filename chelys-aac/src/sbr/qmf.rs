// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The QMF banks of SBR: the encoder's 64-band analysis bank (ISO/IEC
//! 14496-3, 4.B.18.2, Figure 4.B.16), from which the envelopes are
//! estimated, and a 32-band synthesis bank after the decoder's downsampled
//! one (4.6.18.4.3, Figure 4.44), with which the encoder makes the core's
//! input at half the sampling frequency from the analysis bank's lower
//! subbands.

use std::sync::LazyLock;

use super::tables::QMF_WINDOW;

/// The delay of [`Analysis`] followed by [`DownsampledSynthesis`] of its
/// lower 32 subbands, in input samples, a sample more than 9 subband
/// samples: an input sample at time `t` lands at time `(t + 577) / 2` of
/// the output, between two samples where `t` is even.
pub const DOWNSAMPLER_DELAY: usize = 577;

/// A complex subband sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    /// The squared magnitude.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// The subbands, or output samples, whose sums the banks take together, each
/// in the order of its own terms, so that the sums vectorize.
const TOGETHER: usize = 8;

/// `exp(i * pi * (k + 0.5) * (2 * n + 1) / 128)` of the subbands `k` of
/// each group of [`TOGETHER`], by the group and `n`, the real part of each
/// before its imaginary part.
static ANALYSIS_MODULATION: LazyLock<Vec<[[f64; 2 * TOGETHER]; 128]>> = LazyLock::new(|| {
    (0..64 / TOGETHER)
        .map(|group| {
            std::array::from_fn(|n| {
                std::array::from_fn(|i| {
                    let (k, n) = ((group * TOGETHER + i / 2) as f64, n as f64);
                    let phase = std::f64::consts::PI * (k + 0.5) * (2.0 * n + 1.0) / 128.0;
                    if i % 2 == 0 { phase.cos() } else { phase.sin() }
                })
            })
        })
        .collect()
});

/// The 64-band complex analysis bank of 4.B.18.2: each 64 input samples
/// give one subband sample of each of the 64 subbands.
#[derive(Clone, Debug)]
pub struct Analysis {
    /// `x`, the last 640 samples, the newest first.
    x: Box<[f64; 640]>,
}

impl Default for Analysis {
    fn default() -> Self {
        Self::new()
    }
}

impl Analysis {
    pub fn new() -> Self {
        Self {
            x: Box::new([0.0; 640]),
        }
    }

    /// Takes the next 64 samples, oldest first, and gives the subband
    /// sample, `X[k][l]` for this `l` (Figure 4.B.16), of each of the lowest
    /// `subbands` subbands at least. The others `out` may keep.
    pub fn analyze(&mut self, samples: &[f64; 64], subbands: usize, out: &mut [Complex; 64]) {
        // Shift by 64, the oldest discarded, and store the new samples in
        // positions 63 down to 0, the newest in position 0.
        self.x.copy_within(0..576, 64);
        for (n, &s) in samples.iter().enumerate() {
            self.x[63 - n] = s;
        }
        let mut u = [0.0; 128];
        for (n, u) in u.iter_mut().enumerate() {
            *u = (0..5)
                .map(|j| self.x[n + 128 * j] * QMF_WINDOW[n + 128 * j])
                .sum();
        }
        let groups = (out.chunks_exact_mut(TOGETHER).zip(&*ANALYSIS_MODULATION))
            .take(subbands.div_ceil(TOGETHER));
        for (out, rows) in groups {
            let mut sums = [0.0; 2 * TOGETHER];
            for (&u, row) in u.iter().zip(rows) {
                for (sum, m) in sums.iter_mut().zip(row) {
                    *sum += u * m;
                }
            }
            for (i, out) in out.iter_mut().enumerate() {
                *out = Complex {
                    re: sums[2 * i],
                    im: sums[2 * i + 1],
                };
            }
        }
    }
}

/// `exp(i * pi / 64 * (k + 0.5) * (2 * n - 128.5)) / 64` of the samples `n`
/// of each group of [`TOGETHER`], by the group and the subband `k`: the real
/// parts and the imaginary.
#[allow(clippy::type_complexity)]
static SYNTHESIS_MODULATION: LazyLock<Vec<[([f64; TOGETHER], [f64; TOGETHER]); 32]>> =
    LazyLock::new(|| {
        let phase = |k: usize, n: usize| {
            std::f64::consts::PI / 64.0 * (k as f64 + 0.5) * (2.0 * n as f64 - 128.5)
        };
        (0..64 / TOGETHER)
            .map(|group| {
                std::array::from_fn(|k| {
                    let part = |of: fn(f64) -> f64| {
                        std::array::from_fn(|i| of(phase(k, group * TOGETHER + i)) / 64.0)
                    };
                    (part(f64::cos), part(f64::sin))
                })
            })
            .collect()
    });

/// A 32-band synthesis bank after the downsampled synthesis bank of
/// 4.6.18.4.3: each subband sample of 32 subbands gives 32 output samples.
/// After [`Analysis`], of its lower 32 subbands, it gives the input at half
/// the sampling frequency, low-passed below a quarter of it, as a
/// linear-phase filter would, [`DOWNSAMPLER_DELAY`] later.
///
/// Spec gap: 4.B.18 names a downsampler (Figure 4.B.15), and does not say
/// what it is. It is the analysis bank and this one: the core's input is
/// then the low band the decoder's analysis bank finds again (see
/// `the_analysis_is_in_the_scale_of_the_decoders`), and the encoder needs
/// no other filter.
///
/// Spec reading: the bank departs from 4.6.18.4.3 in its modulation,
/// `exp(i * pi / 64 * (k + 0.5) * (2 * n - 128.5))` rather than `(2 * n -
/// 127.5)`: after the encoder's analysis bank, whose modulation is not
/// that of the decoder's analysis bank, the printed one centers the chain's
/// modulation a sample from the center of its windows, which left an error
/// of -45 dB on tones of 100 Hz to 9 kHz at 44.1 kHz; shifted by half a
/// sample of its own, it leaves -56 dB, the error of the windows.
#[derive(Clone, Debug)]
pub struct DownsampledSynthesis {
    /// `v`, of 640 samples.
    v: Box<[f64; 640]>,
}

impl Default for DownsampledSynthesis {
    fn default() -> Self {
        Self::new()
    }
}

impl DownsampledSynthesis {
    pub fn new() -> Self {
        Self {
            v: Box::new([0.0; 640]),
        }
    }

    /// Takes the subband sample of each of the lowest subbands, at most 32,
    /// those above them silent, and gives the next 32 output samples, oldest
    /// first (Figure 4.44).
    pub fn synthesize(&mut self, subbands: &[Complex], out: &mut [f64; 32]) {
        self.v.copy_within(0..576, 64);
        let v = self.v[..64].chunks_exact_mut(TOGETHER);
        for (v, rows) in v.zip(&*SYNTHESIS_MODULATION) {
            let mut sums = [0.0; TOGETHER];
            for (x, (re, im)) in subbands.iter().zip(rows) {
                for (sum, (re, im)) in sums.iter_mut().zip(re.iter().zip(im)) {
                    // Real(X * m)
                    *sum += x.re * re - x.im * im;
                }
            }
            v.copy_from_slice(&sums);
        }
        let mut w = [0.0; 320];
        for n in 0..5 {
            for k in 0..32 {
                w[64 * n + k] = self.v[128 * n + k] * QMF_WINDOW[2 * (64 * n + k)];
                w[64 * n + 32 + k] = self.v[128 * n + 96 + k] * QMF_WINDOW[2 * (64 * n + 32 + k)];
            }
        }
        for (k, out) in out.iter_mut().enumerate() {
            *out = (0..10).map(|n| w[32 * n + k]).sum();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use super::*;

    /// `input` through the analysis bank and the downsampled synthesis bank
    /// of the lower 32 subbands, and the analysis bank's subband samples.
    fn downsample(input: &[f64]) -> (Vec<f64>, Vec<[Complex; 64]>) {
        let mut analysis = Analysis::new();
        let mut synthesis = DownsampledSynthesis::new();
        let (mut out, mut subbands) = (Vec::new(), Vec::new());
        for block in input.chunks_exact(64) {
            let mut x = [Complex::default(); 64];
            analysis.analyze(block.try_into().unwrap(), 64, &mut x);
            let mut half = [0.0; 32];
            synthesis.synthesize(&x[..32], &mut half);
            out.extend_from_slice(&half);
            subbands.push(x);
        }
        (out, subbands)
    }

    /// An impulse comes out as a half-band impulse, symmetric about its
    /// time plus the delay, halved: a linear-phase low-pass filter.
    #[test]
    fn the_downsampler_is_a_linear_phase_half_band_filter() {
        // Odd, so that the impulse lands on a sample of the output.
        for t0 in [6401, 6403, 6463] {
            let mut input = vec![0.0; 64 * 200];
            input[t0] = 1.0;
            let (out, _) = downsample(&input);
            let center = (t0 + DOWNSAMPLER_DELAY) / 2;
            assert!((out[center] - 0.5).abs() < 1e-3, "{}", out[center]);
            for d in 1..100 {
                let (before, after) = (out[center - d], out[center + d]);
                assert!((before - after).abs() < 1e-3, "{d}: {before} {after}");
                // A half-band impulse is zero at every other sample.
                if d % 2 == 0 {
                    assert!(after.abs() < 1e-3, "{d}: {after}");
                }
            }
        }
    }

    /// A tone below a quarter of the sampling frequency comes out whole,
    /// at the delay, to within -55 dB.
    #[test]
    fn the_downsampler_passes_the_lower_half() {
        let fs = 44_100.0;
        for hz in [100.0, 1000.0, 5000.0, 9000.0] {
            let tone = |t: f64| (TAU * hz * t / fs).sin();
            let input: Vec<f64> = (0..64 * 400).map(|t| tone(t as f64)).collect();
            let (out, _) = downsample(&input);
            let delay = DOWNSAMPLER_DELAY as f64;
            let error: f64 = (2000..12_000)
                .map(|t| (out[t] - tone(2.0 * t as f64 - delay)).powi(2))
                .sum::<f64>()
                / 10_000.0;
            assert!(error < 0.5 * 10f64.powf(-5.5), "{hz} Hz: {error:e}");
        }
    }

    /// The decoder's analysis bank (Figure 4.42).
    fn decoder_analysis(input: &[f64]) -> Vec<[Complex; 32]> {
        let mut x = [0.0; 320];
        let mut out = Vec::new();
        for block in input.chunks_exact(32) {
            x.copy_within(0..288, 32);
            for (n, &s) in block.iter().enumerate() {
                x[31 - n] = s;
            }
            let mut u = [0.0; 64];
            for (n, u) in u.iter_mut().enumerate() {
                *u = (0..5)
                    .map(|j| x[n + 64 * j] * QMF_WINDOW[2 * (n + 64 * j)])
                    .sum();
            }
            let mut w = [Complex::default(); 32];
            for (k, w) in w.iter_mut().enumerate() {
                for (n, &u) in u.iter().enumerate() {
                    let phase = PI / 64.0 * (k as f64 + 0.5) * (2.0 * n as f64 - 0.5);
                    w.re += u * 2.0 * phase.cos();
                    w.im += u * 2.0 * phase.sin();
                }
            }
            out.push(w);
        }
        out
    }

    /// The encoder's analysis of a tone gives its subband the energy that
    /// the decoder's analysis gives it from the downsampled tone, so that
    /// envelopes estimated from the one are in the scale of the other.
    #[test]
    fn the_analysis_is_in_the_scale_of_the_decoders() {
        let fs = 44_100.0;
        for hz in [1000.0, 5000.0, 9000.0] {
            let input: Vec<f64> = (0..64 * 400)
                .map(|t| (TAU * hz * t as f64 / fs).sin())
                .collect();
            let (half, encoder) = downsample(&input);
            let decoder = decoder_analysis(&half);
            let k = (hz / (fs / 128.0)) as usize;
            let mean = |x: &mut dyn Iterator<Item = f64>, n: usize| x.sum::<f64>() / n as f64;
            let ours = mean(&mut encoder[50..].iter().map(|x| x[k].norm_sqr()), 350);
            let theirs = mean(&mut decoder[50..].iter().map(|x| x[k].norm_sqr()), 350);
            assert!(
                (ours / theirs - 1.0).abs() < 0.01,
                "{hz} Hz: {ours} {theirs}"
            );
        }
    }
}

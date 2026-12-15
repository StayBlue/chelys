// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The hybrid analysis filterbank of 10 and 20 stereo bands (ISO/IEC
//! 14496-3, 8.6.5.3, Figure 8.20), with which the encoder analyzes its
//! channels' QMF subband samples (8.C.6.2): QMF subband 0 split into 8 sub
//! subbands, of which two pairs are added, subbands 1 and 2 into 2 each,
//! and the other 61 kept, into 71 sub subbands.

use crate::sbr::qmf::Complex;

use super::tables::{G0, G1};

/// The sub subbands of the hybrid filterbank of 10 and 20 stereo bands
/// (`NR_BANDS`, 8.6.5.5.1).
pub const SUB_SUBBANDS: usize = 71;

/// The delay of the filters that split the lower QMF subbands, in subband
/// samples: they are 13 long and of linear phase (8.6.5.3).
pub const FILTER_DELAY: usize = 6;

/// The filters of Figure 8.20, each of 13 taps.
#[derive(Clone, Debug)]
pub struct Hybrid {
    /// `G_q^0[n] = g0[n] * exp(i * 2 * pi / 8 * (q + 0.5) * (n - 6))`, of
    /// type A, by `q`.
    type_a: [[Complex; 13]; 8],
    /// `G_q^p[n] = g1,2[n] * cos(2 * pi / 2 * q * (n - 6))`, of type B, by
    /// `q`.
    type_b: [[f64; 13]; 2],
}

impl Default for Hybrid {
    fn default() -> Self {
        Self::new()
    }
}

impl Hybrid {
    pub fn new() -> Self {
        let mut type_a = [[Complex::default(); 13]; 8];
        for (q, filter) in type_a.iter_mut().enumerate() {
            for (n, tap) in filter.iter_mut().enumerate() {
                let phase = std::f64::consts::TAU / 8.0 * (q as f64 + 0.5) * (n as f64 - 6.0);
                *tap = Complex {
                    re: G0[n] * phase.cos(),
                    im: G0[n] * phase.sin(),
                };
            }
        }
        let mut type_b = [[0.0; 13]; 2];
        for (q, filter) in type_b.iter_mut().enumerate() {
            for (n, tap) in filter.iter_mut().enumerate() {
                let phase = std::f64::consts::PI * q as f64 * (n as f64 - 6.0);
                *tap = G1[n] * phase.cos();
            }
        }
        Self { type_a, type_b }
    }

    /// The sub subband samples at `qmf[at]`'s time, the filters' delay
    /// compensated: each split subband filtered from `qmf[at - 6]` to
    /// `qmf[at + 6]`, the others `qmf[at]`, in the order of Figure 8.20.
    ///
    /// # Panics
    ///
    /// If `qmf` does not hold the 6 subband samples before `at` and the 6
    /// after: a caller's error.
    pub fn analyze(&self, qmf: &[[Complex; 64]], at: usize) -> [Complex; SUB_SUBBANDS] {
        assert!(
            at >= FILTER_DELAY && at + FILTER_DELAY < qmf.len(),
            "the subband samples the filters span"
        );
        // y[at] = sum over n of G[n] * x[at + 6 - n].
        let filter_a = |filter: &[Complex; 13]| {
            let mut y = Complex::default();
            for (n, g) in filter.iter().enumerate() {
                let x = qmf[at + FILTER_DELAY - n][0];
                y.re += g.re * x.re - g.im * x.im;
                y.im += g.re * x.im + g.im * x.re;
            }
            y
        };
        let filter_b = |filter: &[f64; 13], p: usize| {
            let mut y = Complex::default();
            for (n, &g) in filter.iter().enumerate() {
                let x = qmf[at + FILTER_DELAY - n][p];
                y.re += g * x.re;
                y.im += g * x.im;
            }
            y
        };
        let add = |a: Complex, b: Complex| Complex {
            re: a.re + b.re,
            im: a.im + b.im,
        };
        let a: Vec<Complex> = self.type_a.iter().map(filter_a).collect();
        let mut s = [Complex::default(); SUB_SUBBANDS];
        s[0] = a[6];
        s[1] = a[7];
        s[2] = a[0];
        s[3] = a[1];
        s[4] = add(a[2], a[5]);
        s[5] = add(a[3], a[4]);
        s[6] = filter_b(&self.type_b[1], 1);
        s[7] = filter_b(&self.type_b[0], 1);
        s[8] = filter_b(&self.type_b[0], 2);
        s[9] = filter_b(&self.type_b[1], 2);
        s[10..].copy_from_slice(&qmf[at][3..]);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbr::qmf::Analysis;

    /// The energy of each sub subband, over a second of a tone of
    /// `cycles` cycles per 128 samples, a QMF subband's width.
    fn energies(cycles: f64) -> Vec<f64> {
        let mut analysis = Analysis::new();
        let qmf: Vec<[Complex; 64]> = (0..400)
            .map(|l| {
                let block: [f64; 64] = std::array::from_fn(|i| {
                    let t = (64 * l + i) as f64;
                    (std::f64::consts::TAU * cycles * t / 128.0).cos()
                });
                let mut x = [Complex::default(); 64];
                analysis.analyze(&block, 64, &mut x);
                x
            })
            .collect();
        let hybrid = Hybrid::new();
        let mut e = vec![0.0; SUB_SUBBANDS];
        for at in 20..390 {
            for (e, s) in e.iter_mut().zip(hybrid.analyze(&qmf, at)) {
                *e += s.norm_sqr();
            }
        }
        e
    }

    fn loudest(e: &[f64]) -> usize {
        (0..e.len()).max_by(|&a, &b| e[a].total_cmp(&e[b])).unwrap()
    }

    /// The encoder's analysis bank puts a tone's positive frequency where
    /// the decoder's does, so that the sub subbands run up in frequency
    /// as Table 8.48 maps them: QMF subband 0's quarters to sub subbands 2
    /// to 5, subband 1's halves to 6 and 7, subband 2's to 8 and 9.
    #[test]
    fn tones_land_in_their_sub_subbands() {
        for (cycles, k) in [
            (0.125, 2),
            (0.375, 3),
            (0.625, 4),
            (0.875, 5),
            (1.25, 6),
            (1.75, 7),
            (2.25, 8),
            (2.75, 9),
            (3.5, 10),
            (20.5, 27),
        ] {
            let e = energies(cycles);
            assert_eq!(loudest(&e), k, "{cycles} cycles");
            let total: f64 = e.iter().sum();
            assert!(e[k] > 0.5 * total, "{cycles} cycles: {:.3}", e[k] / total);
        }
    }
}

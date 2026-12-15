// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The MDCT of the filterbanks, as clause C.3.1.2 of ISO/IEC 13818-7
//! writes it:
//!
//! `X_k = 2 * sum_{n=0}^{N-1} z_n cos(2 pi / N (n + n_0)(k + 1/2))` for
//! `0 <= k < N/2`, with `n_0 = (N/2 + 1) / 2`,
//!
//! computed through a DCT-IV of `N/2` points and a complex DFT of `N/4`.
//!
//! With `M = N/2`, the cosine's argument is `pi / M (m + 1/2)(k + 1/2)`
//! for `m = n + M/2`, whose cosine is even about `m = -1/2` and odd about
//! `m = M - 1/2`. So the `N` windowed samples fold into `M`, with which the
//! sum is a DCT-IV, `Y_k = sum_{m=0}^{M-1} u_m cos(pi / M (m + 1/2)(k +
//! 1/2))`:
//!
//! `u_m = -z_{3M/2 - 1 - m} - z_{3M/2 + m}` for `0 <= m < M/2`, and
//! `u_m = z_{m - M/2} - z_{3M/2 - 1 - m}` for `M/2 <= m < M`.
//!
//! The DCT-IV takes the `M/2` complex values `v_p = (u_{2p} + i u_{M - 1 -
//! 2p}) e^(-i pi (4p + 1) / 4M)`, their DFT `V_q`, and `W_q = V_q e^(-i pi
//! q / M)`; then `Y_{2q} = Re W_q` and `Y_{M - 1 - 2q} = -Im W_q`.

use std::f64::consts::PI;

use crate::fft::{Complex, Fft, Pair};

/// The most lines of any window: the 1024 of a long one.
const MAX_LINES: usize = 1024;

/// `e^(i * angle)`.
fn unit(angle: f64) -> Complex {
    let (im, re) = angle.sin_cos();
    Complex { re, im }
}

/// The MDCT of one window length, with its twiddle factors precomputed.
#[derive(Debug)]
pub struct Mdct {
    /// `e^(-i pi (4p + 1) / 4M)` for `p < M/2`, those of `p` and `p + M/4`
    /// together.
    pre: Vec<Pair>,
    /// `2 e^(-i pi q / M)` for `q < M/2`: the twiddle after the DFT, with
    /// the MDCT's factor of 2.
    post: Vec<Pair>,
    fft: Fft,
}

impl Mdct {
    /// The MDCT of windows of `window_len` samples, `N`.
    ///
    /// # Panics
    ///
    /// If `window_len` is not a power of two from 8 to twice
    /// `MAX_LINES`, 1024: a caller's error.
    pub fn new(window_len: usize) -> Self {
        assert!(
            window_len.is_power_of_two() && (8..=2 * MAX_LINES).contains(&window_len),
            "an MDCT of {window_len} samples"
        );
        let lines = window_len / 2;
        let m = lines as f64;
        let pre = |p: usize| unit(-PI * (4 * p + 1) as f64 / (4.0 * m));
        let post = |q: usize| {
            let w = unit(-PI * q as f64 / m);
            Complex {
                re: 2.0 * w.re,
                im: 2.0 * w.im,
            }
        };
        Self {
            pre: (0..lines / 4)
                .map(|p| Pair::new([p, p + lines / 4].map(pre)))
                .collect(),
            post: (0..lines / 2)
                .step_by(2)
                .map(|q| Pair::new([q, q + 1].map(post)))
                .collect(),
            fft: Fft::new(lines / 2),
        }
    }

    /// The lines of each window, `N/2`.
    pub fn lines(&self) -> usize {
        4 * self.pre.len()
    }

    /// The lines `X_k` of the windowed samples `z`, into `lines`.
    ///
    /// # Panics
    ///
    /// If `z` is not a window's samples, or `lines` not its lines: a
    /// caller's error.
    pub fn transform(&self, z: &[f64], lines: &mut [f64]) {
        let m = self.lines();
        assert_eq!(z.len(), 2 * m, "a window's samples");
        assert_eq!(lines.len(), m, "a window's lines");
        // `v_p` and `v_{p + M/4}`, for `p < M/4`, fold the samples at the
        // same places of the window's quarters.
        let half = m / 2;
        let (first, second) = z.split_at(m);
        let (a, b) = first.split_at(half);
        let (c, d) = second.split_at(half);
        let mut v = [Pair::default(); MAX_LINES / 4];
        let v = &mut v[..m / 4];
        self.fft.transform_from(
            |p| {
                let (up, down) = (2 * p, half - 1 - 2 * p);
                let folded = Pair {
                    re: [-c[down] - d[up], a[up] - b[down]],
                    im: [a[down] - b[up], -c[up] - d[down]],
                };
                folded * self.pre[p]
            },
            v,
        );
        for (q, (v, &post)) in v.iter().zip(&self.post).enumerate() {
            let w = *v * post;
            let up = &mut lines[4 * q..][..3];
            (up[0], up[2]) = (w.re[0], w.re[1]);
            let down = &mut lines[m - 3 - 4 * q..][..3];
            (down[2], down[0]) = (-w.im[0], -w.im[1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The MDCT as clause C.3.1.2 of ISO/IEC 13818-7 writes it, summed
    /// directly.
    fn direct(z: &[f64]) -> Vec<f64> {
        let n = z.len() as f64;
        let n0 = (n / 2.0 + 1.0) / 2.0;
        (0..z.len() / 2)
            .map(|k| {
                let sum: f64 = (z.iter().enumerate())
                    .map(|(i, &z)| z * (2.0 * PI / n * (i as f64 + n0) * (k as f64 + 0.5)).cos())
                    .sum();
                2.0 * sum
            })
            .collect()
    }

    #[test]
    fn matches_the_formula_of_the_standard() {
        for window_len in [8, 16, 256, 2048] {
            let mdct = Mdct::new(window_len);
            let z: Vec<f64> = (0..window_len)
                .map(|n| (n as f64 * 0.731).sin() + 0.25 * (n as f64 * 0.05).cos())
                .collect();
            let mut lines = vec![0.0; window_len / 2];
            mdct.transform(&z, &mut lines);
            let direct = direct(&z);
            let largest = direct.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            for (k, (fast, direct)) in lines.iter().zip(&direct).enumerate() {
                assert!(
                    (fast - direct).abs() <= 1e-12 * largest.max(1.0) * window_len as f64,
                    "N = {window_len}, k = {k}: {fast} against {direct}"
                );
            }
        }
    }
}

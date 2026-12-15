// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The "standard forward FFT" of the psychoacoustic models (clause D.2.4 b)
//! of ISO/IEC 11172-3, clause C.1.4 of ISO/IEC 13818-7): an iterative
//! radix-2 decimation-in-time transform, `X(k) = sum x(n) e^(-2 pi i k n /
//! N)`, without normalisation, and its form for real input, [`RealFft`].

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Complex::mul(self, other)
    }
}

/// Two complex values, the real parts together and the imaginary parts
/// together, so that the compiler works on both at once. Their arithmetic
/// is written out, as closures over the two would be slow in debug builds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pair {
    pub re: [f64; 2],
    pub im: [f64; 2],
}

impl Pair {
    pub fn new([a, b]: [Complex; 2]) -> Self {
        Self {
            re: [a.re, b.re],
            im: [a.im, b.im],
        }
    }

    /// The butterflies of `even` and `odd` with their twiddles: the sums
    /// and the differences.
    #[inline(always)]
    fn butterflies(even: Self, odd: Self, twiddles: Self) -> (Self, Self) {
        let product = odd * twiddles;
        let sums = Self {
            re: [even.re[0] + product.re[0], even.re[1] + product.re[1]],
            im: [even.im[0] + product.im[0], even.im[1] + product.im[1]],
        };
        let differences = Self {
            re: [even.re[0] - product.re[0], even.re[1] - product.re[1]],
            im: [even.im[0] - product.im[0], even.im[1] - product.im[1]],
        };
        (sums, differences)
    }
}

impl std::ops::Mul for Pair {
    type Output = Self;

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        let (a, b) = (self, other);
        Self {
            re: [
                a.re[0] * b.re[0] - a.im[0] * b.im[0],
                a.re[1] * b.re[1] - a.im[1] * b.im[1],
            ],
            im: [
                a.re[0] * b.im[0] + a.im[0] * b.re[0],
                a.re[1] * b.im[1] + a.im[1] * b.re[1],
            ],
        }
    }
}

#[derive(Debug)]
pub struct Fft {
    /// For each butterfly of span 2, the position whose value the bit
    /// reversal brings to its first input, `rev(2m)`; that of its second is
    /// `rev(2m + 1) = rev(2m) + N/2`.
    firsts: Vec<u32>,
    /// The twiddles of the stage of span 4, where the stages after that of
    /// span 2 are odd in number: those after it are taken two at a time.
    second: Option<Pair>,
    /// For each two stages taken together, of spans `2 h` and `4 h`, the
    /// twiddles of their butterflies of values `k` and `k + 1`, for each
    /// even `k` below `h`: of the first stage's and the second's two.
    fours: Vec<Vec<[Pair; 3]>>,
}

impl Fft {
    /// # Panics
    ///
    /// If `size` is not a power of two of at least 2.
    pub fn new(size: usize) -> Self {
        assert!(
            size >= 2 && size.is_power_of_two(),
            "FFT size {size} is not a power of two of at least 2"
        );
        let bits = size.trailing_zeros();
        let firsts = (0..size / 2)
            .map(|m| ((2 * m).reverse_bits() >> (usize::BITS - bits)) as u32)
            .collect();
        // `e^(-2 pi i k / (2 h))` for `k` and `k + 1`.
        let twiddles = |half: usize, k: usize| {
            Pair::new([k, k + 1].map(|k| {
                let angle = -2.0 * PI * (k * (size / (2 * half))) as f64 / size as f64;
                Complex {
                    re: angle.cos(),
                    im: angle.sin(),
                }
            }))
        };
        let mut half = 2;
        let second = (bits % 2 == 0).then(|| {
            half = 4;
            twiddles(2, 0)
        });
        let mut fours = Vec::new();
        while half < size {
            let stages = |k| {
                [
                    twiddles(half, k),
                    twiddles(2 * half, k),
                    twiddles(2 * half, half + k),
                ]
            };
            fours.push((0..half).step_by(2).map(stages).collect());
            half *= 4;
        }
        Self {
            firsts,
            second,
            fours,
        }
    }

    /// The transform into `x`, two values in each, of the values of which
    /// `input(i)` gives those at `i` and `i + N/2`.
    ///
    /// # Panics
    ///
    /// If `x` is not the size the transform was made for.
    #[inline]
    pub fn transform_from(&self, input: impl Fn(usize) -> Pair, x: &mut [Pair]) {
        assert_eq!(x.len(), self.firsts.len(), "FFT input size");
        // The bit reversal, with the butterflies of span 2 taken as their
        // inputs are gathered. Their twiddle is 1, by which multiplying
        // changes nothing but at most the sign of a zero, and is left out.
        for (x, &first) in x.iter_mut().zip(&self.firsts) {
            let Pair { re, im } = input(first as usize);
            *x = Pair {
                re: [re[0] + re[1], re[0] - re[1]],
                im: [im[0] + im[1], im[0] - im[1]],
            };
        }
        self.later_stages(x);
    }

    /// The stages after that of span 2.
    fn later_stages(&self, x: &mut [Pair]) {
        if let Some(twiddles) = self.second {
            for x in x.chunks_exact_mut(2) {
                (x[0], x[1]) = Pair::butterflies(x[0], x[1], twiddles);
            }
        }
        for twiddles in &self.fours {
            let n = twiddles.len();
            for block in x.chunks_exact_mut(4 * n) {
                for (k, twiddles) in twiddles.iter().enumerate() {
                    Self::four(block, k, n, twiddles);
                }
            }
        }
    }

    /// The butterflies of two stages that take `block[k + j * n]` for `j <
    /// 4`, each loaded and stored once for both.
    #[inline(always)]
    fn four(block: &mut [Pair], k: usize, n: usize, twiddles: &[Pair; 3]) {
        let (a, b) = Pair::butterflies(block[k], block[k + n], twiddles[0]);
        let (c, d) = Pair::butterflies(block[k + 2 * n], block[k + 3 * n], twiddles[0]);
        (block[k], block[k + 2 * n]) = Pair::butterflies(a, c, twiddles[1]);
        (block[k + n], block[k + 3 * n]) = Pair::butterflies(b, d, twiddles[2]);
    }
}

/// The FFT of real input of `N` samples, through the FFT of `N / 2`
/// complex ones: the even samples as their real parts and the odd ones as
/// their imaginary parts, giving `Z(k) = E(k) + i O(k)`, where `E` and `O`
/// are the transforms of the even and odd samples. Since those samples are
/// real, `E(k) = (Z(k) + conj(Z(N/2 - k))) / 2` and
/// `O(k) = (Z(k) - conj(Z(N/2 - k))) / 2i`, and
/// `X(k) = E(k) + e^(-2 pi i k / N) O(k)`, with `Z(N/2) = Z(0)`.
#[derive(Debug)]
pub struct RealFft {
    half: Fft,
    /// `e^(-2 pi i k / N)` for `k < N / 2`, and for `k = N / 2`.
    twiddles: Vec<Pair>,
    last_twiddle: Complex,
    /// The complex values of the half-size transform, and the lines given,
    /// kept from one transform to the next for their memory.
    z: Vec<Pair>,
    lines: Vec<Complex>,
}

impl RealFft {
    /// # Panics
    ///
    /// If `size` is not a power of two of at least 4.
    pub fn new(size: usize) -> Self {
        assert!(
            size >= 4 && size.is_power_of_two(),
            "FFT size {size} is not a power of two of at least 4"
        );
        let twiddle = |k: usize| {
            let angle = -2.0 * PI * k as f64 / size as f64;
            Complex {
                re: angle.cos(),
                im: angle.sin(),
            }
        };
        Self {
            half: Fft::new(size / 2),
            twiddles: (0..size / 2)
                .step_by(2)
                .map(|k| Pair::new([twiddle(k), twiddle(k + 1)]))
                .collect(),
            last_twiddle: twiddle(size / 2),
            z: vec![Pair::default(); size / 4],
            lines: vec![Complex::default(); size / 2 + 1],
        }
    }

    /// The lines `X(0)` to `X(N / 2)` of the transform of `x`; the rest are
    /// their conjugates.
    ///
    /// # Panics
    ///
    /// If `x` is not the size the transform was made for.
    pub fn transform(&mut self, x: &[f64]) -> &[Complex] {
        let z = &mut self.z;
        assert_eq!(x.len(), 4 * z.len(), "FFT input size");
        let (low, high) = x.split_at(2 * z.len());
        self.half.transform_from(
            |i| {
                let (low, high) = (&low[2 * i..2 * i + 2], &high[2 * i..2 * i + 2]);
                Pair {
                    re: [low[0], high[0]],
                    im: [low[1], high[1]],
                }
            },
            z,
        );
        // The lines of two `k`, from `Z(k)` and `Z(N/2 - k)`.
        let lines = |zk: Pair, mirrored: Pair, twiddles: Pair| {
            let even = Pair {
                re: [
                    (zk.re[0] + mirrored.re[0]) / 2.0,
                    (zk.re[1] + mirrored.re[1]) / 2.0,
                ],
                im: [
                    (zk.im[0] - mirrored.im[0]) / 2.0,
                    (zk.im[1] - mirrored.im[1]) / 2.0,
                ],
            };
            // (zk - conj(mirrored)) / 2i
            let odd = Pair {
                re: [
                    (zk.im[0] + mirrored.im[0]) / 2.0,
                    (zk.im[1] + mirrored.im[1]) / 2.0,
                ],
                im: [
                    -(zk.re[0] - mirrored.re[0]) / 2.0,
                    -(zk.re[1] - mirrored.re[1]) / 2.0,
                ],
            };
            let (lines, _) = Pair::butterflies(even, odd, twiddles);
            lines
        };
        // Z(N/2) = Z(0), so the first and last lines take Z(0) twice.
        let mut above = z[0];
        for (((to, &zk), &below), &twiddles) in (self.lines.chunks_exact_mut(2))
            .zip(z.iter())
            .zip(z.iter().rev())
            .zip(&self.twiddles)
        {
            let mirrored = Pair {
                re: [above.re[0], below.re[1]],
                im: [above.im[0], below.im[1]],
            };
            above = below;
            let Pair { re, im } = lines(zk, mirrored, twiddles);
            to[0] = Complex {
                re: re[0],
                im: im[0],
            };
            to[1] = Complex {
                re: re[1],
                im: im[1],
            };
        }
        let first = Pair {
            re: [z[0].re[0]; 2],
            im: [z[0].im[0]; 2],
        };
        let last = lines(first, first, Pair::new([self.last_twiddle; 2]));
        self.lines[2 * z.len()] = Complex {
            re: last.re[0],
            im: last.im[0],
        };
        &self.lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transform of `x` in place.
    fn transform(fft: &Fft, x: &mut [Complex]) {
        let (low, high) = x.split_at(x.len() / 2);
        let mut pairs = vec![Pair::default(); low.len()];
        fft.transform_from(|i| Pair::new([low[i], high[i]]), &mut pairs);
        for (x, pair) in x.chunks_exact_mut(2).zip(&pairs) {
            for (i, x) in x.iter_mut().enumerate() {
                *x = Complex {
                    re: pair.re[i],
                    im: pair.im[i],
                };
            }
        }
    }

    #[test]
    fn matches_the_direct_dft() {
        for n in [2, 4, 8, 16, 256, 512] {
            let input: Vec<Complex> = (0..n)
                .map(|t| Complex {
                    re: ((t * 7919) % 31) as f64 - 15.0,
                    im: ((t * 104_729) % 17) as f64 - 8.0,
                })
                .collect();
            let mut fast = input.clone();
            transform(&Fft::new(n), &mut fast);
            for (k, fast) in fast.iter().enumerate() {
                let mut direct = Complex::default();
                for (t, x) in input.iter().enumerate() {
                    let angle = -2.0 * PI * (k * t) as f64 / n as f64;
                    let term = x.mul(Complex {
                        re: angle.cos(),
                        im: angle.sin(),
                    });
                    direct.re += term.re;
                    direct.im += term.im;
                }
                assert!((fast.re - direct.re).abs() < 1e-9, "n {n}, k {k}");
                assert!((fast.im - direct.im).abs() < 1e-9, "n {n}, k {k}");
            }
        }
    }

    #[test]
    fn real_input_matches_the_complex_transform() {
        for n in [4, 8, 256, 1024, 2048] {
            let input: Vec<f64> = (0..n).map(|t| ((t * 7919) % 31) as f64 - 15.0).collect();
            let mut complex: Vec<Complex> =
                (input.iter()).map(|&re| Complex { re, im: 0.0 }).collect();
            transform(&Fft::new(n), &mut complex);
            let mut fft = RealFft::new(n);
            let real = fft.transform(&input);
            assert_eq!(real.len(), n / 2 + 1);
            for (k, (real, complex)) in real.iter().zip(&complex).enumerate() {
                assert!((real.re - complex.re).abs() < 1e-9, "n {n}, k {k}");
                assert!((real.im - complex.im).abs() < 1e-9, "n {n}, k {k}");
            }
        }
    }
}

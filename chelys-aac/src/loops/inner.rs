// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The quantization of a channel's lines (clause C.7.4), and the inner
//! iteration loop's count of their bits (`bit_count()`, clause C.7.4.5).

use std::ops::Range;

use crate::channel::{self, CodedChannel, CodedGroup, FRAME_LINES};
use crate::noiseless::clipping::{self, Clipping};
use crate::noiseless::codebooks::MAX_MAGNITUDE;
use crate::noiseless::pulses::Pulses;
use crate::noiseless::scalefactors;
use crate::noiseless::sections::{self, BandValue, Counted, PseudoBands, Sections};
use crate::noiseless::spectrum::{self, BookBits};
use crate::sampling_frequency::SamplingFrequency;
use crate::scalefactor_bands::{GroupBands, MAX_BANDS, Transform};

use super::ChannelCoding;

/// `SF_OFFSET` (clauses 11.3.3 and C.7.4): `sf_decoder = common_scalefac
/// - scalefactor + SF_OFFSET`.
const SF_OFFSET: i32 = 100;

/// `MAGIC_NUMBER` (clause C.7.4), which the quantizer adds before
/// truncating.
const MAGIC_NUMBER: f64 = 0.4054;

/// `MAX_QUANT` (clause C.7.2.1): "the maximum quantized value which can be
/// encoded in the bitstream, defined as 8191".
const MAX_QUANT: f64 = MAX_MAGNITUDE as f64;

/// A magnitude that no codebook codes, at which the quantizer stops.
const BEYOND_MAGNITUDE: f64 = 2.0 * MAX_QUANT;

/// The scale of `x_quant = int(mdct_scaled * 2^(-3/16 *
/// common_scalefac) + MAGIC_NUMBER)` (clause C.7.4.2) in a band of the
/// scalefactor `sf_decoder` (see [`Lines::quantize`]), from a table of
/// every scalefactor.
fn step_scale(sf_decoder: u8) -> f64 {
    static TABLE: std::sync::OnceLock<[f64; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|sf| (-3.0 / 16.0 * f64::from(sf as i32 - SF_OFFSET)).exp2())
    });
    table[usize::from(sf_decoder)]
}

/// `int(magnitude)` (clause C.7.4), the integer part of a magnitude of 0 to
/// [`BEYOND_MAGNITUDE`]: rounded to the nearest integer by adding 2^52,
/// which leaves it in the low bits of the sum, and lowered by 1 where that
/// rounded up. The same as `magnitude as i32`, in operations that the
/// compiler can vectorize.
fn truncate(magnitude: f64) -> i32 {
    const SHIFT: f64 = (1u64 << 52) as f64;
    let shifted = magnitude + SHIFT;
    let rounded_up = shifted - SHIFT > magnitude;
    shifted.to_bits() as i32 - i32::from(rounded_up)
}

/// `x_quant` of `magnitude` (see [`truncate`]) with the sign of `x`.
fn signed(magnitude: f64, x: f64) -> i32 {
    with_sign(truncate(magnitude), x)
}

/// `magnitude` with the sign of `x`.
fn with_sign(magnitude: i32, x: f64) -> i32 {
    // 0 or -1, which negates by a complement and an increment.
    let sign = -i32::from(x < 0.0);
    (magnitude ^ sign) - sign
}

/// `|x|^(3/4)`, as `(|x| * |x|^(1/2))^(1/2)`: two square roots, which the
/// processor computes, rather than a call to the C library's `pow`. It
/// differs from `pow` by about the last bit.
fn power_three_quarters(x: f64) -> f64 {
    let x = x.abs();
    (x * x.sqrt()).sqrt()
}

/// `|x|^(4/3)` of each magnitude the codebooks code, by magnitude: the
/// decoder's inverse quantization (clause 10.3), for the distortion of
/// the lines. A table, which loops take once.
pub(super) fn powers_four_thirds() -> &'static [f64; MAX_MAGNITUDE as usize + 1] {
    static TABLE: std::sync::OnceLock<[f64; MAX_MAGNITUDE as usize + 1]> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|q| (q as f64).powf(4.0 / 3.0)))
}

/// `2^(1/4 * (sf_decoder - SF_OFFSET))`: the decoder's gain of a band with
/// the scalefactor `sf_decoder` (clause 11.3.3), from a table of every
/// scalefactor.
pub(super) fn decoder_gain(sf_decoder: u8) -> f64 {
    static TABLE: std::sync::OnceLock<[f64; 256]> = std::sync::OnceLock::new();
    let table = TABLE
        .get_or_init(|| std::array::from_fn(|sf| (0.25 * f64::from(sf as i32 - SF_OFFSET)).exp2()));
    table[usize::from(sf_decoder)]
}

/// The error of the line `x` quantized with the step of the scalefactor
/// `sf_decoder` (see [`Lines::quantize`]) and restored as the decoder
/// restores it: the restored line less `x`. A magnitude beyond what the
/// codebooks code is taken as the largest they do.
pub fn restoration_error(x: f64, sf_decoder: u8) -> f64 {
    let scaled = power_three_quarters(x) * step_scale(sf_decoder) + MAGIC_NUMBER;
    let magnitude = truncate(scaled.min(MAX_QUANT)) as usize;
    let restored = powers_four_thirds()[magnitude] * decoder_gain(sf_decoder);
    (restored - x.abs()).copysign(x)
}

/// The weights of lines that no filter of temporal noise shaping spans.
#[cfg(test)]
static UNWEIGHTED: [f64; FRAME_LINES] = [1.0; FRAME_LINES];

/// A channel's lines with the powers the quantizer takes of them, taken
/// once for every step tried, and the weight of each line's quantization
/// error in its band's distortion.
pub struct Lines<'a> {
    spectrum: &'a [f64; FRAME_LINES],
    weights: &'a [f64; FRAME_LINES],
    /// `abs(mdct_line)^(3/4)`: `mdct_scaled` of clause C.7.4.1 with every
    /// scalefactor 0.
    scaled: [f64; FRAME_LINES],
    /// One past the last line that is not zero: those above quantize to
    /// zero at every step.
    end: usize,
}

impl<'a> Lines<'a> {
    /// Lines that no filter shaped, whose errors are weighed alike.
    #[cfg(test)]
    pub fn new(spectrum: &'a [f64; FRAME_LINES]) -> Self {
        Self::weighted(spectrum, &UNWEIGHTED)
    }

    /// Lines whose quantization errors count in their bands' distortion
    /// by `weights`: each by how far the decoder's filters of temporal
    /// noise shaping raise it (see [`NoiseGains`](crate::tns::NoiseGains)).
    pub fn weighted(spectrum: &'a [f64; FRAME_LINES], weights: &'a [f64; FRAME_LINES]) -> Self {
        let scaled = spectrum.map(power_three_quarters);
        Self {
            spectrum,
            weights,
            scaled,
            end: spectrum
                .iter()
                .rposition(|&x| x != 0.0)
                .map_or(0, |i| i + 1),
        }
    }

    pub fn spectrum(&self) -> &'a [f64; FRAME_LINES] {
        self.spectrum
    }

    pub fn weights(&self) -> &'a [f64; FRAME_LINES] {
        self.weights
    }

    /// `start_common_scalefac = ceiling(16/3 * log2(max_mdct_line^(3/4) /
    /// MAX_QUANT))` (clause C.7.2.1) of the lines `range`, one scalefactor
    /// band's, as the `global_gain` it would be sent with, within its range:
    /// the finest step at which each of them can be coded.
    ///
    /// Spec gap: for lines whose largest is below about 0.005 (at the
    /// decoder's scale), the formula gives a step below the range of
    /// `global_gain`, `common_scalefac` -100, which clause C.7.2.1 does not
    /// provide for. The step is raised to the range's, the finest the
    /// bitstream can send: the lines are coded with fewer levels than
    /// `MAX_QUANT`, as many as that step gives them.
    pub fn finest_step(&self, range: Range<usize>) -> u8 {
        let largest = self.scaled[range].iter().fold(0.0f64, |a, &x| a.max(x));
        let start = (16.0 / 3.0 * (largest / MAX_QUANT).log2()).ceil();
        (start + f64::from(SF_OFFSET)).clamp(0.0, 255.0) as u8
    }

    /// The finest step at which every line of `range` quantizes to zero:
    /// at which `int(x * 2^(-3/16 * (sf_decoder - SF_OFFSET)) +
    /// MAGIC_NUMBER)` is 0 for the largest power of 3/4 `x` of its lines, or
    /// the largest `global_gain` if none is.
    pub fn zero_step(&self, range: Range<usize>) -> u8 {
        zero_step(self.scaled[range].iter().fold(0.0f64, |a, &x| a.max(x)))
    }

    /// Quantizes the lines `range` with the step of the scalefactor
    /// `sf_decoder` (clause C.7.4.5, `quantize_spectrum`) into `x_quant`,
    /// carrying the sign of each line.
    ///
    /// `x_quant(i) = int(mdct_scaled(i) * 2^(-3/16 * common_scalefac) +
    /// MAGIC_NUMBER)`, where `int` truncates, and `mdct_scaled(i) =
    /// abs(mdct_line(i))^(3/4) * 2^(3/16 * scalefactor(sb))` (clause
    /// C.7.4.1): with `sf_decoder = common_scalefac - scalefactor +
    /// SF_OFFSET`, `abs(mdct_line(i))^(3/4) * 2^(-3/16 * (sf_decoder -
    /// SF_OFFSET))`. Magnitudes beyond [`MAX_MAGNITUDE`] are left beyond it,
    /// for counting to refuse. Gives the largest magnitude.
    ///
    /// Spec reading: clause C.7.4 gives the quantizer first as `int((abs(
    /// mdct_line) * 2^(-1/4 * (sf_decoder - SF_OFFSET)))^(3/4) +
    /// MAGIC_NUMBER)`, the inverse of the decoder's, then, with
    /// `sf_decoder = common_scalefac - scalefactor + SF_OFFSET`, as
    /// `2^(-1/4 * (scalefactor - common_scalefac))`, whose sign is the
    /// opposite of what the substitution gives, and of clauses C.7.4.1,
    /// C.7.4.2 and C.7.4.5, and of the text after it ("a positive change
    /// increases the magnitude of x_quant"). The second form is taken as
    /// misprinted, with the sign of the scalefactor reversed, and the first
    /// and clauses C.7.4.1 and C.7.4.2 are followed. The distortion of
    /// clause C.7.4.3 and its attenuation, which take the reversed sign
    /// too, are read alike (see [`Self::coded_at`]).
    pub fn quantize(&self, sf_decoder: u8, range: Range<usize>, x_quant: &mut [i32]) -> u32 {
        let scale = step_scale(sf_decoder);
        let end = range.end.min(self.end).max(range.start);
        let (coded, above) = x_quant.split_at_mut(end - range.start);
        let lines = (coded.iter_mut())
            .zip(&self.scaled[range.start..end])
            .zip(&self.spectrum[range.start..end]);
        // The lines above `end` are zeros.
        let mut largest = 0;
        for ((q, &scaled), &x) in lines {
            let magnitude = truncate((scaled * scale + MAGIC_NUMBER).min(BEYOND_MAGNITUDE));
            largest = largest.max(magnitude);
            *q = with_sign(magnitude, x);
        }
        above.fill(0);
        largest as u32
    }

    /// The distortion of the lines `range`, one scalefactor band's,
    /// quantized with the step of the scalefactor `sf_decoder` into
    /// `x_quant`, the energy of the lines so decoded, and their bits in
    /// their best codebook; the distortion is infinite where no codebook
    /// codes them.
    ///
    /// Clause C.7.4.3 sums the errors of the lines that the decoder
    /// requantizes, by `2^(1/4 * (scalefactor(sb) - common_scalefac))`; each
    /// line's error is weighed as [`Self::weighted`] says, and its energy
    /// likewise.
    ///
    /// Spec reading: the clause takes the scalefactor with the sign
    /// reversed, as the second form of the quantizer in clause C.7.4 does
    /// (see [`Self::quantize`]); the lines are requantized by the decoder's
    /// gain, `2^(1/4 * (common_scalefac - scalefactor(sb)))`, `2^(1/4 *
    /// (sf_decoder - SF_OFFSET))`.
    pub fn coded_at(&self, sf_decoder: u8, range: Range<usize>, x_quant: &mut [i32]) -> CodedBand {
        self.quantize(sf_decoder, range.clone(), x_quant);
        let Some(bits) = spectrum::least_bits(x_quant) else {
            return CodedBand {
                distortion: f64::INFINITY,
                energy: 0.0,
                bits: 0,
            };
        };
        let (gain, powers) = (decoder_gain(sf_decoder), powers_four_thirds());
        // Every band has a multiple of 4 lines, whose errors are vectorized.
        let (mut errors, mut energies) = ([0.0; 4], [0.0; 4]);
        let fours = (self.spectrum[range.clone()].chunks_exact(4))
            .zip(x_quant.chunks_exact(4))
            .zip(self.weights[range].chunks_exact(4));
        for ((lines, quantized), weights) in fours {
            let powers: [f64; 4] =
                std::array::from_fn(|i| powers[quantized[i].unsigned_abs() as usize]);
            for i in 0..4 {
                let line = powers[i] * gain;
                let error = lines[i].abs() - line;
                errors[i] += error * error * weights[i];
                energies[i] += line * line * weights[i];
            }
        }
        CodedBand {
            distortion: errors.iter().sum(),
            energy: energies.iter().sum(),
            bits,
        }
    }
}

/// One scalefactor band's lines quantized with a step (see
/// [`Lines::coded_at`]).
#[derive(Clone, Copy, Debug)]
pub struct CodedBand {
    pub distortion: f64,
    pub energy: f64,
    pub bits: u32,
}

/// What one scalefactor band's lines take within its allowed distortion,
/// as [`band_need`] finds it.
#[derive(Clone, Copy, Debug)]
pub struct BandNeed {
    /// The step, as the band's `sf_decoder`, or `None` where its lines can
    /// quantize to zero.
    pub step: Option<u8>,
    /// The bits of its lines at that step.
    pub bits: u32,
}

/// What `lines`, one scalefactor band's, take within `allowed`: a step at
/// which their distortion is within it, and at the next coarser step is
/// not, or no step where their energy is within it, as they can then
/// quantize to zero; and the bits they take quantized with it, those of the
/// band's `spectral_data()` in its best codebook (see
/// [`spectrum::least_bits`]).
///
/// The step is searched as `search` says, between the smallest that codes
/// every line (see [`Lines::finest_step`]) and the largest `global_gain`,
/// taking the distortion to grow with the step; where even the smallest
/// exceeds `allowed`, it is taken. The distortion can grow and fall again
/// over a few steps, and the step found from an estimate is then the one
/// near the estimate, which a search by bisection need not find, nor that
/// one the coarsest step within `allowed`.
pub fn band_need(
    lines: &[f64],
    weights: &[f64],
    allowed: f64,
    search: Search,
    scratch: &mut BandScratch,
) -> BandNeed {
    let scaled = &mut scratch.scaled[..lines.len()];
    for (scaled, &x) in scaled.iter_mut().zip(lines) {
        *scaled = power_three_quarters(x);
    }
    let Some(step) = coarsest_step(scaled, lines, weights, allowed, search) else {
        return BandNeed {
            step: None,
            bits: 0,
        };
    };
    let scale = step_scale(step);
    let x_quant = &mut scratch.x_quant[..lines.len()];
    for ((q, &scaled), &x) in x_quant.iter_mut().zip(&*scaled).zip(lines) {
        *q = signed((scaled * scale + MAGIC_NUMBER).min(BEYOND_MAGNITUDE), x);
    }
    BandNeed {
        step: Some(step),
        bits: spectrum::least_bits(x_quant).unwrap_or(u32::MAX / 8),
    }
}

/// How [`band_need`] searches a band's step within its allowance.
///
/// A variable or mean rate, whose loops take the steps found (see
/// [`within_allowance`](super::allowance::within_allowance)), searches by
/// bisection; a constant rate,
/// which only estimates bits with these steps, from an estimate, which
/// takes fewer trials. Graded with PEAQ (GstPEAQ 0.6.1, black box), on the
/// tuning set of 51 tracks of 9 kinds of music at 44.1 kHz in stereo, the
/// search from an estimate moved the means of the variable rate's levels
/// 20, 50 and 80 by +0.002, -0.001 and -0.001, better on 30, 16 and 11
/// tracks and worse on 18, 30 and 28, with 0.17% and 0.09% more bits and
/// 0.10% fewer, and those of the constant rate at 64, 128 and 192 kbit/s
/// by +0.003, +0.001 and +0.001.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Search {
    /// By successive approximation, from the smallest step that codes every
    /// line (see [`Lines::finest_step`]) to the largest `global_gain`.
    Bisection,
    /// From an estimate of the step (see `estimated_step`), by steps away
    /// from it, doubling the distance, until one is on the other side of
    /// the allowance, then by bisection.
    FromEstimate,
}

/// A step, as the `sf_decoder` of a band, at which the distortion of
/// `lines`, one scalefactor band's, whose powers of 3/4 are `scaled`, is
/// within `allowed`, and at the next coarser step is not, each line's error
/// weighed by `weights`, searched as `search` says; `None` where their
/// energy so weighed is within it, as they can quantize to zero.
fn coarsest_step(
    scaled: &[f64],
    lines: &[f64],
    weights: &[f64],
    allowed: f64,
    search: Search,
) -> Option<u8> {
    debug_assert!(lines.len() % 4 == 0);
    let energy: f64 = lines.iter().zip(weights).map(|(x, w)| x * x * w).sum();
    if energy <= allowed {
        return None;
    }
    let largest = scaled.iter().fold(0.0f64, |a, &x| a.max(x));
    // Whether the distortion of the lines quantized with the step of
    // `sf_decoder` is within `allowed`, from their magnitudes alone. Where
    // even the largest quantizes to zero, the distortion is the energy of
    // the lines, summed alike, which exceeds `allowed`.
    let powers = powers_four_thirds();
    let within = |sf_decoder: u8| {
        let (scale, gain) = (step_scale(sf_decoder), decoder_gain(sf_decoder));
        if truncate((largest * scale + MAGIC_NUMBER).min(BEYOND_MAGNITUDE)) == 0 {
            return false;
        }
        // The sum of errors, none of them negative, only grows: once past
        // `allowed`, it stays past it. Looked at every 4 lines, of which
        // every band has a multiple, it lets their errors be vectorized.
        let mut distortion = 0.0;
        let fours = scaled.chunks_exact(4).zip(lines.chunks_exact(4));
        for ((scaled, lines), weights) in fours.zip(weights.chunks_exact(4)) {
            let magnitudes: [i32; 4] = std::array::from_fn(|i| {
                truncate((scaled[i] * scale + MAGIC_NUMBER).min(BEYOND_MAGNITUDE))
            });
            let requantized =
                magnitudes.map(|magnitude| powers[(magnitude as u32).min(MAX_MAGNITUDE) as usize]);
            let errors: [f64; 4] = std::array::from_fn(|i| {
                let error = lines[i].abs() - requantized[i] * gain;
                error * error * weights[i]
            });
            for error in errors {
                distortion += error;
            }
            if distortion > allowed {
                return false;
            }
        }
        true
    };
    let start = (16.0 / 3.0 * (largest / MAX_QUANT).log2()).ceil() + f64::from(SF_OFFSET);
    let start = start.clamp(0.0, 255.0) as u8;
    // The coarsest step within `allowed`, between `fits`, which is, and
    // `exceeds`, which is not, bisected; `start` is taken where even it
    // exceeds.
    let (mut fits, mut exceeds) = match search {
        Search::Bisection => {
            let surely_within = surely_within(lines, weights, allowed);
            let within = |sf_decoder| surely_within(sf_decoder) || within(sf_decoder);
            if !within(start) {
                return Some(start);
            }
            let (mut fits, mut exceeds) = (u16::from(start), u16::from(u8::MAX) + 1);
            while exceeds - fits > 1 {
                let middle = (fits + exceeds) / 2;
                if within(middle as u8) {
                    fits = middle;
                } else {
                    exceeds = middle;
                }
            }
            return Some(fits as u8);
        }
        // From the estimate, steps away from it, doubling the distance,
        // until one is on the other side.
        Search::FromEstimate => {
            let roots = (lines.iter().zip(weights))
                .map(|(x, w)| x.abs().sqrt() * w)
                .sum();
            let estimate = estimated_step(roots, allowed).round().clamp(0.0, 255.0) as u8;
            let estimate = estimate.max(start);
            let (mut fits, mut exceeds) = (u16::from(estimate), u16::from(estimate));
            if within(estimate) {
                // Coarser steps.
                let mut distance = 1;
                loop {
                    exceeds = fits + distance;
                    if exceeds > u16::from(u8::MAX) {
                        exceeds = u16::from(u8::MAX) + 1;
                        break;
                    }
                    if !within(exceeds as u8) {
                        break;
                    }
                    fits = exceeds;
                    distance *= 2;
                }
            } else {
                // Finer steps, to `start`.
                let mut distance = 1;
                loop {
                    if exceeds == u16::from(start) {
                        return Some(start);
                    }
                    fits = exceeds.saturating_sub(distance).max(u16::from(start));
                    if within(fits as u8) {
                        break;
                    }
                    exceeds = fits;
                    distance *= 2;
                }
            }
            (fits, exceeds)
        }
    };
    while exceeds - fits > 1 {
        let middle = (fits + exceeds) / 2;
        if within(middle as u8) {
            fits = middle;
        } else {
            exceeds = middle;
        }
    }
    Some(fits as u8)
}

/// Whether the distortion of `lines`, each line's error weighed by
/// `weights`, is within `allowed` at a step, as the `sf_decoder` of a band,
/// whatever levels they quantize to, so that it need not be measured; for
/// steps at which every line can be coded.
///
/// Where the decoder's gain is `g`, a line `x` is `s = (|x| / g)^(3/4)`
/// before it is rounded to a level within `1 - MAGIC_NUMBER` below `s` or
/// `MAGIC_NUMBER` above it. As `s^(4/3)` grows by at most `4/3 * t^(1/3)`
/// for each unit up to `t`, its error is at most `g * 4/3 * (1 -
/// MAGIC_NUMBER) * (s + MAGIC_NUMBER)^(1/3)`, and as `(a + b)^(2/3) <=
/// a^(2/3) + b^(2/3)`, the square of that at most
/// `c * (g^(3/2) * |x|^(1/2) + MAGIC_NUMBER^(2/3) * g^2)`, with
/// `c = (4/3 * (1 - MAGIC_NUMBER))^2`, which is taken a thousandth larger,
/// far more than the rounding of either sum.
fn surely_within(lines: &[f64], weights: &[f64], allowed: f64) -> impl Fn(u8) -> bool {
    let (mut roots, mut units) = (0.0, 0.0);
    for (x, weight) in lines.iter().zip(weights) {
        roots += x.abs().sqrt() * weight;
        units += weight;
    }
    let c = 1.001 * (4.0 / 3.0 * (1.0 - MAGIC_NUMBER)).powi(2);
    units *= MAGIC_NUMBER.cbrt().powi(2);
    move |sf_decoder| {
        let gain = decoder_gain(sf_decoder);
        c * (gain * gain.sqrt() * roots + gain * gain * units) <= allowed
    }
}

/// An estimate of the coarsest step, as the `sf_decoder` of a band, at
/// which the distortion of its lines is within `allowed`, from which
/// [`coarsest_step`] searches; `roots` is `sum(|x|^(1/2))` over its lines,
/// each weighed by its error's weight. Where the decoder's gain is `g`, a
/// line `x` quantizes to `(|x| / g)^(3/4)`, the levels about it lie `4/3 *
/// |x|^(1/4) * g^(3/4)` apart, and its error, taken as spread evenly over a
/// level, has an energy of a twelfth of that squared, `4/27 * |x|^(1/2) *
/// g^(3/2)`. Summed over the lines, it is `allowed` at `g = (allowed /
/// (4/27 * sum(|x|^(1/2))))^(2/3)`, the step `4 * log2(g)` above
/// `SF_OFFSET`. Lines of few levels err otherwise, but the estimate is
/// mostly within a step of the step searched for.
pub fn estimated_step(roots: f64, allowed: f64) -> f64 {
    8.0 / 3.0 * (allowed / (4.0 / 27.0 * roots)).log2() + f64::from(SF_OFFSET)
}

/// The finest step, as the `sf_decoder` of a band, at which every line of
/// a band whose largest power of 3/4 is `largest` quantizes to zero: where
/// `int(largest * 2^(-3/16 * (sf_decoder - SF_OFFSET)) + MAGIC_NUMBER)` is
/// 0, or the largest `global_gain` if none is.
fn zero_step(largest: f64) -> u8 {
    if largest == 0.0 {
        return 0;
    }
    let zero = |sf_decoder: u8| {
        truncate((largest * step_scale(sf_decoder) + MAGIC_NUMBER).min(BEYOND_MAGNITUDE)) == 0
    };
    let estimate = 16.0 / 3.0 * (largest / (1.0 - MAGIC_NUMBER)).log2() + f64::from(SF_OFFSET);
    let mut step = estimate.floor().clamp(0.0, 255.0) as u8;
    while step > 0 && zero(step - 1) {
        step -= 1;
    }
    while step < u8::MAX && !zero(step) {
        step += 1;
    }
    step
}

/// The memory [`band_need`] works in, for the lines of any band.
pub struct BandScratch {
    scaled: [f64; FRAME_LINES],
    x_quant: [i32; FRAME_LINES],
}

impl Default for BandScratch {
    fn default() -> Self {
        Self {
            scaled: [0.0; FRAME_LINES],
            x_quant: [0; FRAME_LINES],
        }
    }
}

/// The `quantized_at` of a band of a [`Counting`]'s lines that were set to
/// zero.
const UNQUANTIZED: u16 = u16::MAX;

/// A band's bits in each codebook and the least of them (see
/// [`spectrum::bits_by_codebook`]), and the `sf_decoder` its lines were
/// quantized with.
#[derive(Clone, Copy)]
struct BandCount {
    quantized_at: u16,
    bits: BookBits,
    least: u32,
}

impl BandCount {
    const NONE: Self = Self {
        quantized_at: UNQUANTIZED,
        bits: [0; 12],
        least: 0,
    };
}

/// The coding of a channel's lines that the loops last counted, with the
/// scalefactors that it was counted with.
pub struct Counting<'a> {
    lines: Lines<'a>,
    coding: ChannelCoding<'a>,
    /// `scalefactor(sb)` (clause C.7.4.1) of each band of each window group:
    /// how many steps of the quantizer each is amplified by. All 0 to start
    /// with (clause C.7.2.1).
    pub scalefactors: Vec<[u8; MAX_BANDS]>,
    /// The lines quantized at the step counted last, and the largest
    /// magnitude of each group's bands.
    x_quant: [i32; FRAME_LINES],
    largest: Vec<[u32; MAX_BANDS]>,
    /// The `sf_decoder` that each group's bands of `x_quant` were quantized
    /// with, or [`UNQUANTIZED`] where they were set to zero: a band of the
    /// same `sf_decoder` is not quantized again.
    quantized_at: Vec<[u16; MAX_BANDS]>,
    /// The bits each group's bands were last counted in, kept for a band
    /// counted again with the same lines.
    band_counts: Vec<[BandCount; MAX_BANDS]>,
    /// Each group's lines counted at the step counted last, which each
    /// count counts into.
    counted: Vec<Counted>,
    /// The clippings of a long window's lines counted last (see
    /// [`clipping::clippings`]), kept to reuse their memory.
    clippings: Vec<Clipping>,
    /// The bands of noise and in intensity stereo that the coding sends
    /// whatever its lines: those below these, all of them unless
    /// [`leave_unsent`] leaves some unsent.
    noise_limit: usize,
    intensity_limit: usize,
    /// The pulses and the sections chosen for the lines of a long window at
    /// the step counted last, where the coding clips them.
    clipped: Option<(Pulses, Sections)>,
    /// The `sf_decoder` of each group's bands below `max_sfb` at the step
    /// counted last, if it fits.
    sf_decoder: Vec<Vec<u8>>,
    /// The step and the bands sent of the count last made, if it fitted,
    /// and the scalefactors it was made with: what the lines, their counts
    /// and `sf_decoder` above hold.
    fitted_at: Option<(u8, usize)>,
    fitted_scalefactors: Vec<[u8; MAX_BANDS]>,
    /// The bits of the coding counted last but for those that its sections
    /// and pulses change.
    unsectioned_bits: u32,
}

impl<'a> Counting<'a> {
    /// The coding of `lines` as `coding` asks, with every scalefactor 0,
    /// not yet counted.
    pub fn new(lines: Lines<'a>, coding: ChannelCoding<'a>) -> Self {
        let groups = coding.windows.groups(coding.sampling_frequency).count();
        Self {
            lines,
            coding,
            scalefactors: vec![[0; MAX_BANDS]; groups],
            x_quant: [0; FRAME_LINES],
            largest: vec![[0; MAX_BANDS]; groups],
            quantized_at: vec![[UNQUANTIZED; MAX_BANDS]; groups],
            band_counts: vec![[BandCount::NONE; MAX_BANDS]; groups],
            counted: (coding.windows.groups(coding.sampling_frequency))
                .map(Counted::new)
                .collect(),
            clippings: Vec::new(),
            noise_limit: MAX_BANDS,
            intensity_limit: MAX_BANDS,
            clipped: None,
            sf_decoder: vec![Vec::with_capacity(MAX_BANDS); groups],
            fitted_at: None,
            unsectioned_bits: 0,
            fitted_scalefactors: vec![[0; MAX_BANDS]; groups],
        }
    }

    /// The bits of the coding at the step `common_gain`, counted as
    /// [`Self::count_at`] counts them, whether the bits available hold them
    /// or not; `None` where it cannot be coded.
    pub fn bits_at(&mut self, common_gain: u8) -> Option<u32> {
        let available_bits = self.coding.available_bits;
        // More than any channel takes.
        self.coding.available_bits = u32::MAX / 4;
        let bits = (self.count_at(common_gain, MAX_BANDS)).then(|| self.counted_bits());
        self.coding.available_bits = available_bits;
        if bits.is_some_and(|bits| bits > available_bits) {
            self.fitted_at = None;
        }
        bits
    }

    pub fn available_bits(&self) -> u32 {
        self.coding.available_bits
    }

    pub fn sampling_frequency(&self) -> SamplingFrequency {
        self.coding.sampling_frequency
    }

    /// See [`ChannelCoding::quiet_lowered_db`].
    pub fn quiet_lowered_db(&self) -> f64 {
        self.coding.quiet_lowered_db
    }

    pub fn lines(&self) -> &Lines<'a> {
        &self.lines
    }

    /// The window groups' bands, each with its first line in the channel.
    pub fn groups(&self) -> impl Iterator<Item = (usize, GroupBands)> + use<'a> {
        (self.coding.windows).groups_with_start(self.coding.sampling_frequency)
    }

    /// The scalefactor `sf_decoder` of band `sb` of group `g` at the step
    /// `common_gain`, the `global_gain` of a band whose scalefactor is 0:
    /// `common_scalefac - scalefactor + SF_OFFSET` (clause C.7.4), if it is
    /// within the range of 0 to 255 that clause 11.3.2 allows.
    pub fn sf_decoder(&self, common_gain: u8, g: usize, sb: usize) -> Option<u8> {
        u8::try_from(i32::from(common_gain) - i32::from(self.scalefactors[g][sb])).ok()
    }

    /// Quantizes the lines with the step `common_gain`, `common_scalefac +
    /// SF_OFFSET`, and the scalefactors, sending the scalefactor bands below
    /// `band_limit` at most, and counts their bits as the bitstream codes
    /// them (`bit_count()`, clause C.7.4.5): whether they fit the bits
    /// available. A line that no codebook codes does not, nor does a
    /// scalefactor outside its range or a difference of scalefactors that
    /// the scalefactor codebook does not code.
    ///
    /// Spec gap: the loops give `common_scalefac` and each band's
    /// scalefactor (clause C.7.1), not `global_gain`, which is "typically
    /// the value of the first active scalefactor" (clause 8.3.2.5). It is
    /// taken as the scalefactor of the first band that sends one and has a
    /// line that is not zero, so that the first difference sent is 0; a
    /// band of zeros before it repeats it (see
    /// [`scalefactors`](crate::noiseless::scalefactors)). The bits counted
    /// are those the channel is written in.
    ///
    /// Where the coding asks for it, the lines of a long window are clipped
    /// where that saves bits (see [`clipping`], which clips no short
    /// windows): "the noiseless coding is done inside the quantizer inner
    /// loop", and spectrum clipping is its first step (clause C.8.1), so
    /// each count clips the lines it quantized, and the loops count the
    /// bits of the coding as clipped.
    /// The distortion of the loops (clause C.7.4.3) is that of the
    /// quantized lines, which clipping leaves to the decoder to restore.
    pub fn count_at(&mut self, common_gain: u8, band_limit: usize) -> bool {
        self.fitted_at = None;
        let fits = self.count(common_gain, band_limit);
        if fits {
            self.fitted_at = Some((common_gain, band_limit));
            self.fitted_scalefactors.copy_from_slice(&self.scalefactors);
        }
        fits
    }

    /// [`Self::count_at`], but for keeping what it fitted.
    fn count(&mut self, common_gain: u8, band_limit: usize) -> bool {
        for (g, (start, bands)) in self.groups().enumerate() {
            let sent = band_limit.min(bands.num_swb());
            for sb in 0..sent {
                let Some(sf_decoder) = self.sf_decoder(common_gain, g, sb) else {
                    return false;
                };
                if self.quantized_at[g][sb] == u16::from(sf_decoder) {
                    continue;
                }
                let band = bands.band(sb);
                let range = start + band.start..start + band.end;
                let lines = &mut self.x_quant[range.clone()];
                self.largest[g][sb] = self.lines.quantize(sf_decoder, range, lines);
                self.quantized_at[g][sb] = u16::from(sf_decoder);
            }
            self.x_quant[start + bands.offset(sent)..start + bands.lines()].fill(0);
            self.largest[g][sent..].fill(0);
            self.quantized_at[g][sent..].fill(UNQUANTIZED);
        }
        let ChannelCoding {
            windows,
            available_bits,
            common_window,
            least_max_sfb,
            ..
        } = self.coding;
        let (intensity, noise) = (self.coding.intensity, self.coding.noise);
        let (noise_limit, intensity_limit) = (self.noise_limit, self.intensity_limit);
        let pseudo = |g: usize| {
            let intensity = intensity.map_or(PseudoBands::NONE, |i| i.bands[g]);
            let noise = noise.map_or(PseudoBands::NONE, |n| n.bands[g]);
            (intensity.below(intensity_limit)).union(noise.below(noise_limit))
        };
        let pseudo_end = (0..self.largest.len())
            .map(|g| pseudo(g).end())
            .max()
            .unwrap_or(0);
        let max_sfb = (self.largest.iter())
            .map(|largest| sections::max_sfb_of_largest(largest))
            .max()
            .unwrap_or(0)
            .max(least_max_sfb)
            .max(pseudo_end);
        for (g, (_, bands)) in self.groups().enumerate() {
            let pseudo = pseudo(g);
            if !self.counted[g].classify(bands, max_sfb, pseudo, &self.largest[g]) {
                return false;
            }
        }
        for g in 0..self.sf_decoder.len() {
            let mut sf_decoder = std::mem::take(&mut self.sf_decoder[g]);
            sf_decoder.clear();
            for sb in 0..max_sfb {
                let Some(value) = self.sf_decoder(common_gain, g, sb) else {
                    return false;
                };
                sf_decoder.push(value);
            }
            self.sf_decoder[g] = sf_decoder;
        }
        // The scalefactors sent do not depend on the sections, but for those
        // of bands of zeros, which the sections count.
        let groups = (self.counted.iter().zip(&self.sf_decoder).enumerate()).map(
            |(g, (sections, sf_decoder))| scalefactors::Group {
                sections,
                scalefactors: sf_decoder,
                positions: intensity.map_or(&[][..], |i| &i.positions[g][..]),
                noise_energies: noise.map_or(&[][..], |n| &n.energies[g][..]),
            },
        );
        let Some(scalefactor_bits) = scalefactors::bits(self.global_gain(common_gain), groups)
        else {
            return false;
        };
        let tns = self.coding.tns;
        self.unsectioned_bits =
            channel::bits(windows, common_window, &Pulses::NONE, tns, scalefactor_bits)
                + self.coding.element_bits[max_sfb];
        // Only long windows are clipped (see clipping's spec reading).
        let clip = self.coding.spectrum_clipping && windows.sequence.transform() == Transform::Long;
        let mut least_bits = self.unsectioned_bits;
        for (g, (start, bands)) in self.groups().enumerate() {
            let lines = &self.x_quant[start..start + bands.lines()];
            // The coding cannot fit once the least bits of the bands counted
            // exceed those left, but where clipping may lower them.
            let budget = if clip {
                u32::MAX
            } else {
                match available_bits.checked_sub(least_bits) {
                    Some(budget) => budget,
                    None => return false,
                }
            };
            let (quantized_at, counts) = (&self.quantized_at[g], &mut self.band_counts[g]);
            let band_bits = |sfb: usize, class: usize, lines: &[i32]| {
                let at = quantized_at[sfb];
                let count = &mut counts[sfb];
                if at == UNQUANTIZED || count.quantized_at != at {
                    let bits = spectrum::bits_by_codebook(lines, class);
                    *count = BandCount {
                        quantized_at: at,
                        bits,
                        least: spectrum::least(&bits, class),
                    };
                }
                (count.bits, count.least)
            };
            let group = &mut self.counted[g];
            if !group.count_classified(lines, budget, band_bits) {
                return false;
            }
            least_bits += group.least_bits();
        }
        if clip {
            let ((_, bands), counted) = (self.groups().zip(&self.counted))
                .next()
                .expect("a long window");
            clipping::clippings(&self.x_quant, bands, counted, &mut self.clippings);
            self.clipped = Some(clipping::choose(counted, &mut self.clippings));
            return self.counted_bits() <= available_bits;
        }
        // Whether the sections fit the bits left, the last group's chosen
        // only as far as it takes to tell.
        let mut left = available_bits - self.unsectioned_bits;
        for (g, group) in self.counted.iter().enumerate() {
            let last = g + 1 == self.counted.len();
            let bits = group.coding_bits(if last { left } else { 0 });
            match left.checked_sub(bits) {
                Some(rest) => left = rest,
                None => return false,
            }
        }
        true
    }

    /// The bits that the coding counted last, which fitted, takes, with
    /// those its coding adds to its element (see
    /// [`ChannelCoding::element_bits`]).
    pub fn counted_bits(&self) -> u32 {
        self.unsectioned_bits
            + match &self.clipped {
                Some((pulses, sections)) => {
                    pulses.bits() - Pulses::NONE.bits() + sections.coding_bits()
                }
                None => self.counted.iter().map(|group| group.coding_bits(0)).sum(),
            }
    }

    /// Makes `available_bits` the bits the channel is to fit, every
    /// scalefactor 0, as before the loops.
    pub fn refit(&mut self, available_bits: u32) {
        self.coding.available_bits = available_bits;
        for scalefactors in &mut self.scalefactors {
            scalefactors.fill(0);
        }
        self.fitted_at = None;
    }

    /// `global_gain` for the bands and scalefactors counted last: the
    /// scalefactor of the first band that sends one and has a line that is
    /// not zero; or, where no band has, the one that sends the first noise
    /// energy best (see [`scalefactors::noise_global_gain`]), or, without
    /// noise, `common_gain`, which no band then uses.
    fn global_gain(&self, common_gain: u8) -> u8 {
        let first = |value: BandValue| {
            (self.counted.iter().enumerate()).find_map(|(g, group)| {
                (group.bands_with_values())
                    .find(|&(_, sent)| sent == value)
                    .map(|(sb, _)| (g, sb))
            })
        };
        if let Some((g, sb)) = first(BandValue::Scalefactor) {
            return self.sf_decoder[g][sb];
        }
        (self.coding.noise.zip(first(BandValue::NoiseEnergy)))
            .map_or(common_gain, |(noise, (g, sb))| {
                scalefactors::noise_global_gain(noise.energies[g][sb])
            })
    }

    /// The channel of the lines quantized at the step `common_gain` with
    /// the scalefactors, sending the bands below `band_limit` at most, which
    /// fit: the coding last counted, if it was made so, or else counted
    /// again.
    ///
    /// # Panics
    ///
    /// If that coding does not fit: a caller's error.
    pub fn into_channel(mut self, common_gain: u8, band_limit: usize) -> CodedChannel {
        let counted = self.fitted_at == Some((common_gain, band_limit))
            && self.fitted_scalefactors == self.scalefactors;
        if !counted {
            assert!(self.count_at(common_gain, band_limit), "a coding that fits");
        }
        let global_gain = self.global_gain(common_gain);
        let (pulses, sections) = match self.clipped {
            Some((pulses, sections)) => (pulses, vec![sections]),
            None => (
                Pulses::NONE,
                self.counted.iter().map(Counted::choose).collect(),
            ),
        };
        let mut lines = self.x_quant;
        pulses.clip(&mut lines);
        let groups = (sections.into_iter())
            .zip(self.sf_decoder)
            .enumerate()
            .map(|(g, (sections, scalefactors))| CodedGroup {
                positions: (self.coding.intensity).map_or(Vec::new(), |i| {
                    i.positions[g][..sections.max_sfb()].to_vec()
                }),
                noise_energies: (self.coding.noise)
                    .map_or(Vec::new(), |n| n.energies[g][..sections.max_sfb()].to_vec()),
                sections,
                scalefactors,
            })
            .collect();
        CodedChannel::new(
            self.coding.windows,
            self.coding.sampling_frequency,
            global_gain,
            *self.coding.tns,
            pulses,
            lines,
            groups,
        )
        .expect("the scalefactors were counted")
    }
}

/// Sets `counting` to the largest step, with every scalefactor 0, leaving
/// unsent what does not fit the bits available at it, and gives the bands
/// whose lines it sends, all of them unless the rest does not fit.
///
/// Spec gap: ISO/IEC 14496-3 does not say what to do where the bands of
/// perceptual noise substitution cost more than the channel's bits, which
/// Annex 4.B.11 chooses by the signal alone, or the bands in intensity
/// stereo that a right channel sends whatever its lines. A channel sends
/// those whatever its step, and at the lowest constant rates their noise
/// energies alone took more than a frame's bits: in stereo at 44.1 kHz
/// from 32 kbit/s down, and in mono from 16. The highest bands of noise are
/// left unsent, one at a time, and then those in intensity stereo, until
/// the largest step fits; their lines are zero, and they decode to silence.
/// The steps are then chosen in the bits the bands left leave. Only frames
/// that do not fit otherwise are coded so. Choosing fewer bands of noise
/// beforehand, to leave the lines more, is not done.
///
/// Spec gap: nor does Annex C say what to do with lines whose coding does
/// not fit even at the largest step that `global_gain` allows, as from
/// samples far beyond full scale at the lowest bitrates. At that step, the
/// highest scalefactor bands are left unsent too, one at a time, until the
/// rest fit; the channel without any fits, as the lowest bitrate is that
/// of frames of channels without lines (see
/// [`StreamConfig::min_bits_per_second`](crate::stream::StreamConfig::min_bits_per_second)).
///
/// # Panics
///
/// If not even a channel without lines fits in the available bits: a
/// caller's error.
pub fn leave_unsent(counting: &mut Counting) -> usize {
    for scalefactors in &mut counting.scalefactors {
        scalefactors.fill(0);
    }
    let limits = std::iter::once((MAX_BANDS, MAX_BANDS))
        .chain((0..MAX_BANDS).rev().map(|limit| (limit, MAX_BANDS)))
        .chain((0..MAX_BANDS).rev().map(|limit| (0, limit)));
    for (noise_limit, intensity_limit) in limits {
        (counting.noise_limit, counting.intensity_limit) = (noise_limit, intensity_limit);
        if counting.count_at(u8::MAX, MAX_BANDS) {
            return MAX_BANDS;
        }
    }
    (0..MAX_BANDS)
        .rev()
        .find(|&band_limit| counting.count_at(u8::MAX, band_limit))
        .unwrap_or_else(|| {
            panic!(
                "not even a channel without lines fits in {} bits",
                counting.coding.available_bits
            )
        })
}

/// The bits that a channel's coding is estimated to take for each line
/// that is not zero, by [`estimated_shift`]. This,
/// [`ESTIMATED_BITS_PER_MAGNITUDE_BIT`] and [`ESTIMATED_BITS_PER_BAND`]
/// were fitted to the shifts that [`choose_steps`] ends on, for 4 tracks at
/// 44.1 kHz in stereo at 64, 128 and 192 kbit/s.
///
/// [`choose_steps`]: super::steps::choose_steps
const ESTIMATED_BITS_PER_VALUE: f64 = 2.4;
/// The bits estimated for each bit of the magnitude of a line above that
/// of 1.
const ESTIMATED_BITS_PER_MAGNITUDE_BIT: f64 = 1.0;
/// The bits estimated for the scalefactor and the sections of each band
/// with lines.
const ESTIMATED_BITS_PER_BAND: f64 = 4.0;

/// What [`estimated_shift`] estimates.
pub struct EstimatedShift {
    /// The shift at which the lines are estimated to fit.
    pub shift: f64,
    /// The bits that a step of the shift changes there.
    pub bits_per_step: f64,
    /// The bits of the channel's fields as they are sent without lines,
    /// with those its coding adds to its element.
    pub field_bits: u32,
}

/// The finest shift, in whole steps, at which the lines of `bands`, each
/// given with the step it takes at a shift of 0, are estimated to fit in
/// the bits available to `counting`: where the search of
/// [`choose_steps`](super::steps::choose_steps) starts.
///
/// The bits of the lines are estimated as [`ESTIMATED_BITS_PER_VALUE`] for
/// each line that is not zero and [`ESTIMATED_BITS_PER_MAGNITUDE_BIT`] for
/// each bit of its magnitude. A line is quantized to zero only from a step
/// on, and each step finer adds 3/16 of a bit to the magnitude of every
/// line that is not; so the estimate takes only the shift at which each
/// line stops being zero, from the logarithm of `mdct_scaled`.
pub fn estimated_shift(
    counting: &Counting,
    bands: impl Iterator<Item = (Range<usize>, f64)>,
) -> EstimatedShift {
    /// The shifts told apart, about 0.
    const SHIFTS: usize = 1024;
    let ChannelCoding {
        windows,
        common_window,
        tns,
        element_bits,
        available_bits,
        ..
    } = counting.coding;
    let field_bits = channel::bits(windows, common_window, &Pulses::NONE, tns, 0) + element_bits[0];
    let mut available = f64::from(available_bits.saturating_sub(field_bits));
    // A line is not zero up to the step `z` at which `mdct_scaled *
    // 2^(-3/16 * (z - SF_OFFSET)) + MAGIC_NUMBER >= 1`.
    let lowest = (1.0 - MAGIC_NUMBER).log2();
    let mut lines = [0u16; SHIFTS];
    for (range, step) in bands {
        available -= ESTIMATED_BITS_PER_BAND;
        let offset = f64::from(SF_OFFSET) - lowest * 16.0 / 3.0 - step + (SHIFTS / 2) as f64;
        for &scaled in counting.lines.scaled[range].iter().filter(|&&x| x != 0.0) {
            let shift = offset + approximate_log2(scaled) * 16.0 / 3.0;
            lines[(shift.max(0.0) as usize).min(SHIFTS - 1)] += 1;
        }
    }
    // From the coarsest shift down: the lines not zero, and the bits of
    // their magnitudes in steps of 3/16 of a bit.
    const BITS_PER_MAGNITUDE_STEP: f64 = ESTIMATED_BITS_PER_MAGNITUDE_BIT * 3.0 / 16.0;
    let (mut values, mut magnitude_steps) = (0u32, 0u32);
    let mut estimate = EstimatedShift {
        shift: -((SHIFTS / 2) as f64),
        bits_per_step: 1.0,
        field_bits,
    };
    for shift in (0..SHIFTS).rev() {
        magnitude_steps += values;
        values += u32::from(lines[shift]);
        let bits = ESTIMATED_BITS_PER_VALUE * f64::from(values)
            + BITS_PER_MAGNITUDE_STEP * f64::from(magnitude_steps);
        estimate.bits_per_step = (ESTIMATED_BITS_PER_VALUE * f64::from(lines[shift])
            + BITS_PER_MAGNITUDE_STEP * f64::from(values))
        .max(1.0);
        if bits > available {
            estimate.shift = (shift + 1) as f64 - (SHIFTS / 2) as f64;
            break;
        }
    }
    estimate
}

/// `log2(x)` for positive normal `x`, within 0.09: the bits of `x` taken as
/// a fixed-point number, where the exponent gives the integer part and the
/// mantissa `m` the fraction, approximating `log2(1 + m)` with `m`. The
/// bits of a positive `x` are below 2^63, and are converted as a signed
/// integer, which the processor converts in one instruction.
fn approximate_log2(x: f64) -> f64 {
    const MANTISSA_BITS: u32 = 52;
    const EXPONENT_BIAS: f64 = 1023.0;
    x.to_bits() as i64 as f64 / (1u64 << MANTISSA_BITS) as f64 - EXPONENT_BIAS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling_frequency::SamplingFrequency;
    use crate::window::Windows;

    fn spectrum(f: impl FnMut(usize) -> f64) -> [f64; FRAME_LINES] {
        std::array::from_fn(f)
    }

    #[test]
    fn the_quantizer_inverts_the_decoders_requantization() {
        // At sf_decoder = global_gain, a line decodes to x_quant^(4/3) *
        // 2^(0.25 * (global_gain - 100)) (clauses 10.3 and 11.3.3).
        let lines = spectrum(|i| (i as f64 * 37.5).powf(1.3) * if i % 2 == 0 { 1.0 } else { -1.0 });
        let quantizer = Lines::new(&lines);
        let mut x_quant = [0i32; FRAME_LINES];
        // From the start step, at which the largest line is codable, up.
        assert_eq!(quantizer.finest_step(0..FRAME_LINES), 110);
        for gain in [110, 140, 200] {
            quantizer.quantize(gain, 0..FRAME_LINES, &mut x_quant);
            let step = (0.25 * f64::from(i32::from(gain) - 100)).exp2();
            for (&x, &q) in lines.iter().zip(&x_quant) {
                let decoded = f64::from(q).abs().powf(4.0 / 3.0) * step * f64::from(q.signum());
                // Within the quantizer's step at that magnitude.
                let next = (f64::from(q.abs()) + 1.0).powf(4.0 / 3.0) * step;
                assert!(
                    (x - decoded).abs() <= next - decoded.abs(),
                    "{gain}: {x} as {q}"
                );
                assert!(q == 0 || q.signum() == x.signum() as i32);
            }
        }
    }

    #[test]
    fn truncation_takes_the_integer_part() {
        let magnitude = BEYOND_MAGNITUDE as u32;
        for k in (0..=magnitude).map(f64::from) {
            // k, and the neighbours of k on either side.
            let up = f64::from_bits(k.to_bits() + 1);
            let down = f64::from_bits(k.to_bits().saturating_sub(1));
            for v in [k, up, k + 0.25, k + 0.5, k + 0.75, down] {
                if (0.0..=BEYOND_MAGNITUDE).contains(&v) {
                    assert_eq!(truncate(v), v as i32, "{v}");
                }
            }
        }
        assert_eq!(signed(3.7, -1e-9), -3);
        assert_eq!(signed(3.7, 0.0), 3);
    }

    #[test]
    fn the_quantizer_rounds_up_from_0_5946() {
        // int(x + 0.4054): 0.5946 is the least fraction that rounds up.
        let lines = spectrum(|i| match i {
            0 => 0.5945f64.powf(4.0 / 3.0),
            1 => 0.5947f64.powf(4.0 / 3.0),
            2 => 1.5947f64.powf(4.0 / 3.0),
            _ => 0.0,
        });
        let mut x_quant = [0i32; FRAME_LINES];
        // global_gain 100: common_scalefac 0, a step of 1.
        Lines::new(&lines).quantize(100, 0..FRAME_LINES, &mut x_quant);
        assert_eq!(x_quant[..4], [0, 1, 2, 0]);
    }

    #[test]
    fn the_start_step_codes_the_largest_line() {
        for largest in [1e-3, 1.0, 1234.5, 3.2e7, 6.0e12] {
            let lines = spectrum(|i| if i == 7 { -largest } else { largest / 3.0 });
            let quantizer = Lines::new(&lines);
            let start = quantizer.finest_step(0..FRAME_LINES);
            let mut x_quant = [0i32; FRAME_LINES];
            quantizer.quantize(start, 0..FRAME_LINES, &mut x_quant);
            assert!(x_quant[7].unsigned_abs() <= MAX_MAGNITUDE, "{largest}");
            if start > 0 {
                // One step finer, the largest line is beyond MAX_QUANT
                // before the quantizer rounds it.
                quantizer.quantize(start - 1, 0..FRAME_LINES, &mut x_quant);
                assert!(x_quant[7].unsigned_abs() >= MAX_MAGNITUDE, "{largest}");
            }
        }
    }

    /// At the clamp of the encoder's input, 65536 times full scale, no line
    /// is above `2 * 32768 * 65536 * sum_n w(n)` (clause C.3.1.2), with
    /// the sum of the sine window `2048 * 2 / pi`; the first step for such
    /// a line leaves the loop most of the range of `global_gain`.
    #[test]
    fn the_clamp_leaves_the_start_step_within_global_gain() {
        let bound = 2.0 * 32_768.0 * 65_536.0 * 2048.0 * 2.0 / std::f64::consts::PI;
        let lines = spectrum(|i| if i == 0 { bound } else { 0.0 });
        assert_eq!(Lines::new(&lines).finest_step(0..FRAME_LINES), 201);
    }

    fn noise(seed: u64) -> [f64; FRAME_LINES] {
        let mut state = seed;
        spectrum(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let uniform = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            uniform * 1e6 / (1.0 + i as f64 / 50.0)
        })
    }

    /// The lines as the loops code them, each band allowed the same noise.
    fn coded(lines: &[f64; FRAME_LINES], coding: ChannelCoding<'_>) -> CodedChannel {
        crate::loops::quantize_channel(lines, &UNWEIGHTED, &[[1.0; MAX_BANDS]], coding)
    }

    #[test]
    fn lines_too_loud_for_any_step_lose_their_highest_bands() {
        let fs = SamplingFrequency::Hz8000;
        let lines = spectrum(|i| if i % 2 == 0 { 1e14 } else { -1e14 });
        let silent = CodedChannel::silent(Windows::LONG_SINE, fs).bits(false);
        for available in [silent, silent + 30, 300] {
            let channel = coded(
                &lines,
                ChannelCoding::single(Windows::LONG_SINE, fs, available),
            );
            assert!(channel.bits(false) <= available);
            assert!(channel.max_sfb() < 40);
            if channel.max_sfb() > 0 {
                assert_eq!(channel.global_gain(), u8::MAX);
            }
        }
    }

    /// Where a channel's bits do not pay even for its noise energies, as
    /// at the lowest constant rates, its highest bands of noise are left
    /// unsent until the rest fit; where they pay for them, all are sent.
    #[test]
    fn noise_too_costly_for_the_bits_loses_its_highest_bands() {
        let fs = SamplingFrequency::Hz44100;
        let mut lines = noise(7);
        let set = [!0 << 20, 0, 0, 0, 0, 0, 0, 0];
        let windows = Windows::LONG_SINE;
        let noise = crate::noise_substitution::substitute(windows, fs, &set, &mut lines);
        let all = noise.bands[0].end() - 20;
        let silent = CodedChannel::silent(windows, fs).bits(false);
        let mut sent = Vec::new();
        for available in [silent, silent + 60, silent + 2000] {
            let coding = ChannelCoding {
                noise: Some(&noise),
                ..ChannelCoding::single(windows, fs, available)
            };
            let channel = coded(&lines, coding);
            assert!(channel.bits(false) <= available, "{available}");
            let (group, _) = channel.groups().next().expect("a group");
            let noise_bands = (group.sections.bands_with_values())
                .filter(|&(_, value)| value == BandValue::NoiseEnergy)
                .map(|(sb, _)| sb)
                .collect::<Vec<_>>();
            // The bands sent are the lowest.
            assert!(noise_bands.iter().enumerate().all(|(k, &sb)| sb == 20 + k));
            sent.push(noise_bands.len());
        }
        assert_eq!(sent[0], 0);
        assert!(0 < sent[1] && sent[1] < all, "{sent:?} of {all}");
        assert_eq!(sent[2], all);
    }

    #[test]
    fn amplified_bands_are_sent_with_lower_scalefactors() {
        let fs = SamplingFrequency::Hz44100;
        let lines = noise(9);
        let mut counting = Counting::new(
            Lines::new(&lines),
            ChannelCoding::single(Windows::LONG_SINE, fs, 1 << 20),
        );
        counting.scalefactors[0][3] = 5;
        counting.scalefactors[0][4] = 2;
        let gain = 140;
        assert!(counting.count_at(gain, MAX_BANDS));
        let channel = counting.into_channel(gain, MAX_BANDS);
        let (group, quantized) = channel.groups().next().unwrap();
        assert_eq!(group.scalefactors[2..6], [140, 135, 138, 140]);
        // global_gain is the first band's scalefactor, the first difference
        // 0.
        assert_eq!(channel.global_gain(), 140);
        // The lines of band 3 are quantized with the finer step.
        let bands = GroupBands::long(fs);
        let mut alone = [0i32; FRAME_LINES];
        Lines::new(&lines).quantize(135, 0..FRAME_LINES, &mut alone);
        let band = bands.offset(3)..bands.offset(4);
        assert_eq!(quantized[band.clone()], alone[band]);
    }

    #[test]
    fn a_scalefactor_below_zero_does_not_fit() {
        let fs = SamplingFrequency::Hz44100;
        let lines = noise(9);
        let mut counting = Counting::new(
            Lines::new(&lines),
            ChannelCoding::single(Windows::LONG_SINE, fs, 1 << 20),
        );
        counting.scalefactors[0][3] = 41;
        assert_eq!(counting.sf_decoder(41, 0, 3), Some(0));
        assert_eq!(counting.sf_decoder(40, 0, 3), None);
        assert!(!counting.count_at(40, MAX_BANDS));
    }

    #[test]
    fn a_channel_is_built_from_the_scalefactors_it_is_asked_for() {
        let fs = SamplingFrequency::Hz44100;
        let lines = noise(9);
        let mut counting = Counting::new(
            Lines::new(&lines),
            ChannelCoding::single(Windows::LONG_SINE, fs, 1 << 20),
        );
        assert!(counting.count_at(140, MAX_BANDS));
        // Changed after the count: the channel is counted again with
        // them.
        counting.scalefactors[0][3] = 2;
        let channel = counting.into_channel(140, MAX_BANDS);
        let (group, _) = channel.groups().next().unwrap();
        assert_eq!(group.scalefactors[2..5], [140, 138, 140]);
    }

    /// Lines that quantize to ones and zeros in their upper half but for a
    /// few: those spectrum clipping saves bits on.
    fn sparse_peaks() -> [f64; FRAME_LINES] {
        spectrum(|i| {
            let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
            let x = match i {
                _ if i < 400 => 300.0 / (1.0 + i as f64 / 20.0),
                601 | 620 | 633 => 2000.0,
                _ if i % 4 == 0 => 0.0,
                _ => 60.0,
            };
            sign * x
        })
    }

    /// A channel of `lines` counted at `gain` with clipping `on` or off.
    fn counted_at(
        lines: &[f64; FRAME_LINES],
        windows: Windows,
        on: bool,
        gain: u8,
    ) -> Option<CodedChannel> {
        let fs = SamplingFrequency::Hz44100;
        let coding = ChannelCoding {
            spectrum_clipping: on,
            ..ChannelCoding::single(windows, fs, 1 << 20)
        };
        let mut counting = Counting::new(Lines::new(lines), coding);
        counting
            .count_at(gain, MAX_BANDS)
            .then(|| counting.into_channel(gain, MAX_BANDS))
    }

    /// Clipping codes the same quantized lines in fewer bits, counted as
    /// written, with the lines of its pulses sent as magnitudes of 1.
    #[test]
    fn clipping_codes_the_same_lines_in_fewer_bits() {
        let lines = sparse_peaks();
        let plain = counted_at(&lines, Windows::LONG_SINE, false, 124).unwrap();
        let clipped = counted_at(&lines, Windows::LONG_SINE, true, 124).unwrap();
        assert!(!plain.pulses().is_present());
        assert!(clipped.pulses().is_present());
        assert_eq!(clipped.quantized_lines(), *plain.lines());
        for (line, _) in clipped.pulses().iter() {
            assert_eq!(clipped.lines()[line].abs(), 1);
            assert!(plain.lines()[line].abs() > 1);
        }
        assert!(clipped.bits(false) < plain.bits(false));
        let mut w = chelys_core::__private::bitstream::BitWriter::new();
        crate::raw_data_block::ics::write_individual_channel_stream(&clipped, false, &mut w);
        assert_eq!(w.bit_len() as u32, clipped.bits(false));
    }

    /// The loops fit the bits available with clipping as without, and never
    /// clip short windows.
    #[test]
    fn clipping_fits_the_bits_available() {
        use crate::window::{Grouping, WindowSequence, WindowShape};
        let fs = SamplingFrequency::Hz44100;
        let lines = sparse_peaks();
        let mut pulses = 0;
        for available in (300..4000).step_by(100) {
            let coded = |on: bool| {
                let coding = ChannelCoding {
                    spectrum_clipping: on,
                    ..ChannelCoding::single(Windows::LONG_SINE, fs, available)
                };
                super::tests::coded(&lines, coding)
            };
            let (plain, clipped) = (coded(false), coded(true));
            assert!(plain.bits(false) <= available, "{available}");
            assert!(clipped.bits(false) <= available, "{available}");
            pulses += usize::from(clipped.pulses().is_present());
        }
        assert!(pulses > 0);
        let short = Windows {
            sequence: WindowSequence::EightShort {
                grouping: Grouping::from_starts([true; 8]),
            },
            shape: WindowShape::Sine,
        };
        let channel = counted_at(&lines, short, true, 124).unwrap();
        assert!(!channel.pulses().is_present());
    }

    /// No band's distortion exceeds what [`surely_within`] takes it to be
    /// within, at any step that codes its lines, those lines included that
    /// lie just short of the next level.
    #[test]
    fn distortion_surely_within_an_allowance_is() {
        let mut seed = 5u64;
        let mut uniform = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for trial in 0..400 {
            let level = 10f64.powf(6.0 * uniform());
            let edge = decoder_gain(120);
            let lines: [f64; 16] = std::array::from_fn(|_| match trial % 2 {
                0 => level * (uniform() - 0.5),
                _ => edge * ((8.0 * uniform()).floor() + 0.5945).powf(4.0 / 3.0),
            });
            let weights: [f64; 16] = std::array::from_fn(|_| 0.1 + uniform());
            for step in Lines::new(&std::array::from_fn(|i| lines[i % 16]))
                .finest_step(0..FRAME_LINES)..=255
            {
                let distortion: f64 = (lines.iter().zip(&weights))
                    .map(|(&x, w)| restoration_error(x, step).powi(2) * w)
                    .sum();
                assert!(
                    !surely_within(&lines, &weights, distortion * 0.999)(step) || distortion == 0.0,
                    "{lines:?} at {step}"
                );
            }
        }
    }
}

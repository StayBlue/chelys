// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The quantization of a channel's lines (clause C.7.4) and the inner
//! iteration loop (clause C.7.4.5, figure C.8), which sets
//! `common_scalefac` so that the lines fit the bits available.

use std::ops::Range;

use crate::channel::{self, CodedChannel, CodedGroup, FRAME_LINES};
use crate::noiseless::clipping::{self, Clipping};
use crate::noiseless::codebooks::MAX_MAGNITUDE;
use crate::noiseless::pulses::Pulses;
use crate::noiseless::scalefactors;
use crate::noiseless::sections::{self, BandValue, Counted, PseudoBands, Sections};
use crate::noiseless::spectrum::{self, BookBits};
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
/// decoder's inverse quantization (clause 10.3), for the distortion of the
/// outer loop. A table, which loops take once.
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
    /// See [`Self::start_gain`].
    start: u8,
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
        let largest = scaled.iter().fold(0.0f64, |a, &x| a.max(x));
        let start = (16.0 / 3.0 * (largest / MAX_QUANT).log2()).ceil();
        Self {
            spectrum,
            weights,
            scaled,
            end: spectrum
                .iter()
                .rposition(|&x| x != 0.0)
                .map_or(0, |i| i + 1),
            start: (start + f64::from(SF_OFFSET)).clamp(0.0, 255.0) as u8,
        }
    }

    pub fn spectrum(&self) -> &'a [f64; FRAME_LINES] {
        self.spectrum
    }

    pub fn weights(&self) -> &'a [f64; FRAME_LINES] {
        self.weights
    }

    /// `start_common_scalefac = ceiling(16/3 * log2(max_mdct_line^(3/4) /
    /// MAX_QUANT))` (clause C.7.2.1), as the `global_gain` it is sent with,
    /// within its range: the smallest step at which every line can be
    /// coded.
    ///
    /// Spec gap: for lines whose largest is below about 0.005 (at the
    /// decoder's scale), the formula gives a step below the range of
    /// `global_gain`, `common_scalefac` -100, which clause C.7.2.1 does not
    /// provide for. The step is raised to the range's, the finest the
    /// bitstream can send: the lines are coded with fewer levels than
    /// `MAX_QUANT`, as many as that step gives them.
    pub fn start_gain(&self) -> u8 {
        self.start
    }

    /// [`Self::start_gain`] of the lines `range` alone, one scalefactor
    /// band's: the finest step at which each of them can be coded.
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
    /// too, are read alike (see [`outer_loop`](super::outer::outer_loop)).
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
/// every line (see [`Lines::start_gain`]) and the largest `global_gain`,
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
    /// line (see [`Lines::start_gain`]) to the largest `global_gain`.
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
            let estimate = estimated_step(lines, weights, allowed).max(start);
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
/// which the distortion of `lines`, each line's error weighed by `weights`,
/// is within `allowed`, from which [`coarsest_step`] searches. Where the
/// decoder's gain is `g`, a line `x` quantizes to `(|x| / g)^(3/4)`, the
/// levels about it lie `4/3 * |x|^(1/4) * g^(3/4)` apart, and its error,
/// taken as spread evenly over a level, has an energy of a twelfth of that
/// squared, `4/27 * |x|^(1/2) * g^(3/2)`. Summed over the lines, it is
/// `allowed` at `g = (allowed / (4/27 * sum(|x|^(1/2))))^(2/3)`, the step
/// `4 * log2(g)` above `SF_OFFSET`. Lines of few levels err otherwise, but
/// the estimate is mostly within a step of the step searched for.
fn estimated_step(lines: &[f64], weights: &[f64], allowed: f64) -> u8 {
    let roots: f64 = (lines.iter().zip(weights))
        .map(|(x, w)| x.abs().sqrt() * w)
        .sum();
    let step = 8.0 / 3.0 * (allowed / (4.0 / 27.0 * roots)).log2() + f64::from(SF_OFFSET);
    step.round().clamp(0.0, 255.0) as u8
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

/// A band's quantization before the one a [`Counting`] holds: the
/// `sf_decoder` its lines were quantized with, their largest magnitude and
/// their last count. The outer loop's iterations move a band's step back
/// and forth, amplifying it and then raising the common step, so that a
/// band often returns to the step before its last; it is then not
/// quantized and counted again.
#[derive(Clone, Copy)]
struct PreviousBand {
    quantized_at: u16,
    largest: u32,
    count: BandCount,
}

impl PreviousBand {
    const NONE: Self = Self {
        quantized_at: UNQUANTIZED,
        largest: 0,
        count: BandCount::NONE,
    };
}

/// The coding of a channel's lines that the loops last counted, with the
/// scalefactors of the outer loop that it was counted with.
pub struct Counting<'a> {
    lines: Lines<'a>,
    coding: ChannelCoding<'a>,
    /// `scalefactor(sb)` of the outer loop (clause C.7.4.1) of each band of
    /// each window group: how many steps of the quantizer each is
    /// amplified by. All 0 to start with (clause C.7.2.1).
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
    /// Each group's bands as they were quantized before the quantization
    /// above, and their lines.
    previous: Vec<[PreviousBand; MAX_BANDS]>,
    previous_lines: [i32; FRAME_LINES],
    /// Each group's lines counted at the step counted last, which each
    /// count counts into.
    counted: Vec<Counted>,
    /// The clippings of a long window's lines counted last (see
    /// [`clipping::clippings`]), kept to reuse their memory.
    clippings: Vec<Clipping>,
    /// The bands of noise and in intensity stereo that the coding sends
    /// whatever its lines: those below these, all of them unless
    /// [`first_inner_loop`] leaves some unsent.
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
            previous: vec![[PreviousBand::NONE; MAX_BANDS]; groups],
            previous_lines: [0; FRAME_LINES],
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

    pub fn lines(&self) -> &Lines<'a> {
        &self.lines
    }

    /// The window groups' bands, each with its first line in the channel.
    pub fn groups(&self) -> impl Iterator<Item = (usize, GroupBands)> + use<'a> {
        (self.coding.windows).groups_with_start(self.coding.sampling_frequency)
    }

    /// The `sf_decoder` that the lines of band `sb` of group `g` were last
    /// quantized with, or `None` where they were set to zero.
    pub fn quantized_at(&self, g: usize, sb: usize) -> Option<u8> {
        u8::try_from(self.quantized_at[g][sb]).ok()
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
    /// The distortion of the outer loop (clause C.7.4.3) is that of the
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
                let previous = &mut self.previous[g][sb];
                let (lines, previous_lines) = (
                    &mut self.x_quant[range.clone()],
                    &mut self.previous_lines[range.clone()],
                );
                if previous.quantized_at == u16::from(sf_decoder) {
                    lines.swap_with_slice(previous_lines);
                    std::mem::swap(&mut self.quantized_at[g][sb], &mut previous.quantized_at);
                    std::mem::swap(&mut self.largest[g][sb], &mut previous.largest);
                    std::mem::swap(&mut self.band_counts[g][sb], &mut previous.count);
                    continue;
                }
                previous_lines.copy_from_slice(lines);
                *previous = PreviousBand {
                    quantized_at: self.quantized_at[g][sb],
                    largest: self.largest[g][sb],
                    count: self.band_counts[g][sb],
                };
                self.largest[g][sb] = (self.lines).quantize(sf_decoder, range, lines);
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

    /// Each group's bands with its quantized lines.
    pub fn group_lines(&self) -> impl Iterator<Item = (GroupBands, &[i32])> {
        self.groups()
            .map(move |(start, bands)| (bands, &self.x_quant[start..start + bands.lines()]))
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

/// The inner iteration loop (clause C.7.4.5): quantizes the channel's
/// lines with the scalefactors of `counting`, and searches
/// `common_scalefac` by successive approximation from `start`, as
/// `common_gain`, `common_scalefac + SF_OFFSET`, with a first
/// `quantizer_change` of `change`, for the smallest step whose coding fits
/// in the channel's available bits, of which `counting` keeps the coding.
/// Gives the step, or `None` if none fits up to the largest.
///
/// The later runs of the outer loop start at the step before with a change
/// of 1 (clause C.7.4.5). The first run starts at `start_common_scalefac`
/// (clause C.7.2.1) with a change of 32, which [`first_inner_loop`] ends
/// where this loop would without counting every step it tries.
///
/// Spec reading: the pseudo code of clause C.7.4.5 changes
/// `common_scalefac` after each count, also after the last, which fits,
/// and so ends with it a step below the quantization it counted last, at
/// a step it has not counted, which with bits that fall as the step grows
/// is mostly one that does not fit. Figure C.8 adds `quantizer_change` to
/// `common_scalefac` only where it is not 0, and so ends at the step
/// counted last. The figure is followed: the quantization counted last is
/// the one coded, with the `common_scalefac` it was made with, so that the
/// bits coded are those counted. The pseudo code is followed for the rest,
/// as the figure does not give the values of `quantizer_change` or the
/// rule that keeps it 1 while the bits do not fit. With the steps of 32,
/// 16, 8, 4 and 2 that come before, and bits that fall as the step grows,
/// the step coded is the smallest that fits or the one above it.
///
/// Spec reading: successive approximation assumes that the bits fall as
/// the step grows, and they need not: the noiseless coding of the lines
/// can cost more at a coarser step. Where they do not fall, the search can
/// stop at a step above a finer one that fits, and it is followed as
/// written. For example, at 48 kHz in mono at 6375 bit/s, the third frame
/// of `0.8 * cos(pi * 73 * n / 1024 + 0.9)` costs 70 bits at `global_gain`
/// 167 and 168, 71 at 169 to 172 and 69 at 173; with about 70 bits
/// available it is coded at 173, though 167 and 168 fit.
///
/// Spec reading: `common_scalefac` "must not become less than
/// start_common_scalefac" (clause C.7.2.1), so a change that would take it
/// lower takes it there instead. Where the first count, at the start,
/// fits, every later step is the start again, so the loop ends there.
/// Likewise a change that would take `global_gain` past 255, the largest
/// scalefactor (clause 11.3.2), takes it there instead.
pub fn inner_loop(counting: &mut Counting, start: u8, change: i32) -> Option<u8> {
    let floor = counting.lines.start_gain().min(start);
    successive_approximation(start, floor, change, |gain| {
        counting.count_at(gain, MAX_BANDS)
    })
}

/// The search of [`inner_loop`] from `start`, no finer than `floor`, with a
/// first change of `change`, where `fits` counts whether a step fits: the
/// step it ends on, the one counted last, or `None` if none fits up to the
/// largest.
fn successive_approximation(
    start: u8,
    floor: u8,
    change: i32,
    mut fits: impl FnMut(u8) -> bool,
) -> Option<u8> {
    let mut gain = i32::from(start);
    let mut change = change;
    loop {
        let counted = gain as u8;
        let fits = fits(counted);
        if fits && counted == floor {
            return Some(counted);
        }
        if !fits && counted == u8::MAX {
            return None;
        }
        gain = if fits { gain - change } else { gain + change };
        gain = gain.clamp(i32::from(floor), i32::from(u8::MAX));
        change /= 2;
        if change == 0 && !fits {
            change = 1;
        }
        if change == 0 {
            return Some(counted);
        }
    }
}

/// The step of the first run of the inner loop, at which `counting` keeps
/// its coding, and the bands it sends, all of them unless none fits.
///
/// Spec reading: clause C.7.4.5 starts the first run at
/// `start_common_scalefac` (clause C.7.2.1) with a `quantizer_change` of
/// 32, a successive approximation over most of the range of
/// `common_scalefac`, which takes some seven counts of the lines' bits.
/// For speed, the search here starts instead from the step at which their
/// bits are estimated to fit (see `estimated_gain`), never below
/// `start_common_scalefac`, as the clause requires. From there it goes to
/// finer steps where that step fits, and to coarser ones where it does
/// not, doubling the distance and then bisecting, to a step that fits
/// whose next finer step does not, or `start_common_scalefac`. From it,
/// the step coded is the one the successive approximation would end on if
/// the steps that fit were those from it up, worked out without counting:
/// it or the one above it, which is counted, and where that does not fit,
/// those above it in turn, as the clause's loop does.
///
/// Spec reading: where the bits fall as the step grows, that is the step
/// the successive approximation ends on, and the coding is the same; where
/// they do not, it can stop at another. On 8 tracks of pop music and 3 of
/// rock, with their 3 windows of 3 s with the most frames coded short, at
/// 44.1 kHz in stereo at 64, 128 and 192 kbit/s, it stopped at another in
/// one channel of one frame: near silence at the end of a rock track at
/// 192 kbit/s, where the steps 69 and 71 and above fit and 70 does not,
/// coded at 71 rather than 69. Graded with PEAQ (GstPEAQ 0.6.1, black
/// box), every track's grade was the same as the successive
/// approximation's.
///
/// Spec gap: Annex C does not say what to do with lines whose coding does
/// not fit even at the largest step that `global_gain` allows, as from
/// samples far beyond full scale at the lowest bitrates. At that step,
/// the highest scalefactor bands are left unsent, one at a time, until the
/// rest fit; the channel without any fits, as the lowest bitrate is that
/// of frames of channels without lines (see
/// [`StreamConfig::min_bits_per_second`](crate::stream::StreamConfig::min_bits_per_second)).
///
/// Spec gap: nor does ISO/IEC 14496-3 say what to do where the bands of
/// perceptual noise substitution cost more than the channel's bits, which
/// Annex 4.B.11 chooses by the signal alone, or the bands in intensity
/// stereo that a right channel sends whatever its lines. A channel sends
/// those whatever its step, and at the lowest constant rates their noise
/// energies alone took more than a frame's bits: in stereo at 44.1 kHz
/// from 32 kbit/s down, and in mono from 16. Where not even the largest
/// step fits with every band sent, the highest bands of noise are left
/// unsent, one at a time, and then those in intensity stereo, until it
/// does; their lines are zero, and they decode to silence. The step is
/// then searched for as above, so that the lines take what the bands left
/// leave. Only frames that do not fit otherwise are coded so: of a rock
/// track at 44.1 kHz, in stereo half of the frames at 16 kbit/s and most
/// below, and a few at 24 and 32; in mono most at 8 kbit/s and below, and
/// a few at 12 and 16. Choosing
/// fewer bands of noise beforehand, to leave the lines more, is not done.
///
/// # Panics
///
/// If not even a channel without lines fits in the available bits: a
/// caller's error.
pub fn first_inner_loop(counting: &mut Counting) -> (u8, usize) {
    let floor = counting.lines.start_gain();
    let start = estimated_gain(counting).max(floor);
    if let Some(smallest) = search_from(counting, floor, start) {
        return approximated(counting, floor, smallest);
    }
    for band_limit in (0..MAX_BANDS).rev() {
        if counting.count_at(u8::MAX, band_limit) {
            return (u8::MAX, band_limit);
        }
    }
    // The highest bands of noise left unsent, one at a time, and then
    // those in intensity stereo, until the largest step fits.
    let limits = (0..MAX_BANDS)
        .rev()
        .map(|limit| (limit, MAX_BANDS))
        .chain((0..MAX_BANDS).rev().map(|limit| (0, limit)));
    for (noise_limit, intensity_limit) in limits {
        (counting.noise_limit, counting.intensity_limit) = (noise_limit, intensity_limit);
        if counting.count_at(u8::MAX, MAX_BANDS) {
            let smallest = search_from(counting, floor, start).expect("the largest step fits");
            return approximated(counting, floor, smallest);
        }
    }
    for band_limit in (0..MAX_BANDS).rev() {
        if counting.count_at(u8::MAX, band_limit) {
            return (u8::MAX, band_limit);
        }
    }
    panic!(
        "not even a channel without lines fits in {} bits",
        counting.coding.available_bits
    );
}

/// The step that [`first_inner_loop`] codes where `smallest` is the
/// smallest step that fits, no finer than `floor`, with every band sent:
/// the step the successive approximation of clause C.7.4.5 ends on where
/// the bits fall as the step grows, the smallest that fits or the one above
/// it.
fn approximated(counting: &mut Counting, floor: u8, smallest: u8) -> (u8, usize) {
    let mut gain = successive_approximation(floor, floor, FIRST_CHANGE, |gain| gain >= smallest)
        .expect("the largest step fits");
    while gain != smallest && !counting.count_at(gain, MAX_BANDS) {
        if gain == u8::MAX {
            gain = smallest;
            break;
        }
        gain += 1;
    }
    // The coding kept is that of the step counted last.
    if counting.fitted_at != Some((gain, MAX_BANDS)) {
        assert!(counting.count_at(gain, MAX_BANDS), "a step that fitted");
    }
    (gain, MAX_BANDS)
}

/// `quantizer_change` of the first run of the inner loop (clause
/// C.7.4.5).
const FIRST_CHANGE: i32 = 32;

/// The search of [`first_inner_loop`] from the step `start`, no finer than
/// `floor`: the step it ends on, which fitted though another may have been
/// counted after it, or `None` if not even the largest fits.
fn search_from(counting: &mut Counting, floor: u8, start: u8) -> Option<u8> {
    let mut fits = |gain: u8| counting.count_at(gain, MAX_BANDS);
    // Steps from `start`, doubling the distance, until one does not fit,
    // then bisecting between it and the last that fits.
    let (mut fitting, mut over, mut distance) = (start, start, 1u8);
    if fits(start) {
        // Finer steps.
        loop {
            if fitting == floor {
                return Some(floor);
            }
            let next = fitting.saturating_sub(distance).max(floor);
            if !fits(next) {
                over = next;
                break;
            }
            fitting = next;
            distance = distance.saturating_mul(2);
        }
    } else {
        // Coarser steps.
        loop {
            let next = over.saturating_add(distance);
            if fits(next) {
                fitting = next;
                break;
            }
            if next == u8::MAX {
                return None;
            }
            over = next;
            distance = distance.saturating_mul(2);
        }
    }
    while fitting - over > 1 {
        let middle = over + (fitting - over) / 2;
        if fits(middle) {
            fitting = middle;
        } else {
            over = middle;
        }
    }
    Some(fitting)
}

/// The bits that the noiseless coding of a channel's lines is estimated to
/// take for each line that is not zero, by [`estimated_gain`]. This and
/// [`ESTIMATED_BITS_PER_MAGNITUDE_BIT`] were fitted to the steps that the
/// first run of the inner loop ends on, for the channels of 60 s of pop
/// music at 44.1 kHz in stereo at 128 kbit/s.
const ESTIMATED_BITS_PER_VALUE: f64 = 2.9;
/// The bits estimated for each bit of the magnitude of a line above that
/// of 1, by [`estimated_gain`].
const ESTIMATED_BITS_PER_MAGNITUDE_BIT: f64 = 1.2;

/// The step from which [`first_inner_loop`] searches: the finest, as a
/// `global_gain`, at which the lines of `counting`, with every
/// scalefactor 0, are estimated to fit in the channel's available bits.
///
/// The bits of the channel's fields are counted as they are sent without
/// lines, and those of its lines estimated as
/// [`ESTIMATED_BITS_PER_VALUE`] for each line that is not zero and
/// [`ESTIMATED_BITS_PER_MAGNITUDE_BIT`] for each bit of its magnitude.
/// A line is quantized to zero only from a step on, and each step finer
/// adds 3/16 of a bit to the magnitude of every line that is not; so the
/// estimate takes only the step at which each line stops being zero, from
/// the logarithm of `mdct_scaled`.
///
/// On the channels the constants were fitted to, the estimate is within a
/// step of the smallest step that fits for 97% of them; at 64 and 192
/// kbit/s and in 5.1 at 384 kbit/s, for 70%, 88% and 97%.
fn estimated_gain(counting: &Counting) -> u8 {
    let ChannelCoding {
        windows,
        common_window,
        tns,
        element_bits,
        available_bits,
        ..
    } = counting.coding;
    let fields = channel::bits(windows, common_window, &Pulses::NONE, tns, 0) + element_bits[0];
    let available = f64::from(available_bits.saturating_sub(fields));
    // A line is not zero up to the step `z` at which `mdct_scaled *
    // 2^(-3/16 * (z - SF_OFFSET)) + MAGIC_NUMBER >= 1`. Lines that are zero
    // at every step are left out, and those that are zero at none are
    // counted as if they were from the step after the coarsest.
    let mut steps = [0u16; 257];
    let lowest = (1.0 - MAGIC_NUMBER).log2();
    let lines = &counting.lines;
    for &scaled in &lines.scaled[..lines.end] {
        if scaled == 0.0 {
            continue;
        }
        let z = f64::from(SF_OFFSET) + (approximate_log2(scaled) - lowest) * 16.0 / 3.0;
        if z >= 0.0 {
            steps[z.min(256.0) as i32 as usize] += 1;
        }
    }
    // From the coarsest step down: the lines not zero, and the bits of
    // their magnitudes in steps of 3/16 of a bit.
    let (mut values, mut magnitude_steps) = (u32::from(steps[256]), 0u32);
    for gain in (0..=u8::MAX).rev() {
        magnitude_steps += values;
        values += u32::from(steps[usize::from(gain)]);
        let bits = ESTIMATED_BITS_PER_VALUE * f64::from(values)
            + ESTIMATED_BITS_PER_MAGNITUDE_BIT * 3.0 / 16.0 * f64::from(magnitude_steps);
        if bits > available {
            return gain.saturating_add(1);
        }
    }
    0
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
        assert_eq!(quantizer.start_gain(), 110);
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
            let start = quantizer.start_gain();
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
        assert_eq!(Lines::new(&lines).start_gain(), 201);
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

    /// The first run of the inner loop with every scalefactor 0.
    fn flat(lines: &[f64; FRAME_LINES], fs: SamplingFrequency, available: u32) -> CodedChannel {
        let mut counting = Counting::new(
            Lines::new(lines),
            ChannelCoding::single(Windows::LONG_SINE, fs, available),
        );
        let (gain, band_limit) = first_inner_loop(&mut counting);
        counting.into_channel(gain, band_limit)
    }

    #[test]
    fn the_loop_finds_the_smallest_step_that_fits_or_the_next() {
        let fs = SamplingFrequency::Hz44100;
        for (seed, available) in [(1, 100), (2, 400), (3, 1500), (4, 4000), (5, 12_000)] {
            let lines = noise(seed);
            let channel = flat(&lines, fs, available);
            assert!(channel.bits(false) <= available, "{available}");
            let mut counting = Counting::new(
                Lines::new(&lines),
                ChannelCoding::single(Windows::LONG_SINE, fs, available),
            );
            let start = counting.lines.start_gain();
            let smallest = (start..=u8::MAX)
                .find(|&gain| counting.count_at(gain, MAX_BANDS))
                .unwrap();
            let gain = channel.global_gain();
            assert!(
                (smallest..=smallest + 1).contains(&gain),
                "{available}: {gain}, {smallest}"
            );
            assert!(gain > start + 1, "{available}: the loop ran");
        }
    }

    /// Where the steps that fit are those from one up, the successive
    /// approximation of the first run ends at it or the one above it, from
    /// every start at or below it.
    #[test]
    fn the_first_approximation_ends_at_the_smallest_step_that_fits_or_the_next() {
        for floor in 0..=u8::MAX {
            for smallest in floor..=u8::MAX {
                let gain =
                    successive_approximation(floor, floor, FIRST_CHANGE, |gain| gain >= smallest)
                        .unwrap();
                assert!(
                    gain == smallest || u16::from(gain) == u16::from(smallest) + 1,
                    "{floor} {smallest}: {gain}"
                );
            }
        }
    }

    /// The first run ends where the successive approximation from the start
    /// step does.
    #[test]
    fn the_first_run_ends_where_the_successive_approximation_does() {
        let fs = SamplingFrequency::Hz44100;
        for (seed, available) in [(1, 100), (2, 400), (3, 1500), (4, 4000), (5, 12_000)] {
            let lines = noise(seed);
            let counting = || {
                Counting::new(
                    Lines::new(&lines),
                    ChannelCoding::single(Windows::LONG_SINE, fs, available),
                )
            };
            let mut approximated = counting();
            let start = approximated.lines.start_gain();
            let expected = inner_loop(&mut approximated, start, FIRST_CHANGE).unwrap();
            assert_eq!(first_inner_loop(&mut counting()), (expected, MAX_BANDS));
        }
    }

    #[test]
    fn plenty_of_bits_leave_the_start_step() {
        let fs = SamplingFrequency::Hz48000;
        let lines = noise(2);
        let channel = flat(&lines, fs, 1 << 20);
        assert_eq!(channel.global_gain(), Lines::new(&lines).start_gain());
    }

    #[test]
    fn lines_too_loud_for_any_step_lose_their_highest_bands() {
        let fs = SamplingFrequency::Hz8000;
        let lines = spectrum(|i| if i % 2 == 0 { 1e14 } else { -1e14 });
        let silent = CodedChannel::silent(Windows::LONG_SINE, fs).bits(false);
        for available in [silent, silent + 30, 300] {
            let channel = flat(&lines, fs, available);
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
            let mut counting = Counting::new(Lines::new(&lines), coding);
            let (gain, band_limit) = first_inner_loop(&mut counting);
            let channel = counting.into_channel(gain, band_limit);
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
        // Changed after the count, as the outer loop restores them: the
        // channel is counted again with them.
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

    /// The loops fit the bits available with clipping as without, at a
    /// step no coarser, and never clip short windows.
    #[test]
    fn clipping_fits_the_bits_available() {
        use crate::window::{Grouping, WindowSequence, WindowShape};
        let fs = SamplingFrequency::Hz44100;
        let lines = sparse_peaks();
        let mut pulses = 0;
        for available in [300, 600, 900, 1500] {
            let coded = |on: bool| {
                let coding = ChannelCoding {
                    spectrum_clipping: on,
                    ..ChannelCoding::single(Windows::LONG_SINE, fs, available)
                };
                let mut counting = Counting::new(Lines::new(&lines), coding);
                let (gain, band_limit) = first_inner_loop(&mut counting);
                counting.into_channel(gain, band_limit)
            };
            let (plain, clipped) = (coded(false), coded(true));
            assert!(clipped.bits(false) <= available, "{available}");
            assert!(clipped.global_gain() <= plain.global_gain(), "{available}");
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
            for step in Lines::new(&std::array::from_fn(|i| lines[i % 16])).start_gain()..=255 {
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

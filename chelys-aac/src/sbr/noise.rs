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
//! below `t_o`; tones weaker than `LEAST_TONE` are taken as that strong. A
//! band generated empty has no noise of its own, as one of tones alone, and
//! is given all of the original's: `1 / t_o`.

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

/// The subband samples of a frame.
const FRAME: usize = RATE * 16;

/// How much nearer, in the logarithm of `1 +` the tone, a stronger level
/// of inverse filtering must bring the generated band to the original's
/// to be chosen over a weaker one, so that noise in the estimates does not
/// choose it.
const NEARER: f64 = 0.1;

/// The weakest tone, as strong as the noise beside it times the value,
/// that the noise floors keep: a weaker one in the original is taken as
/// this strong, and one no stronger in the generated band needs no noise
/// added. Estimates over a frame find tones this weak in noise too, and
/// noise added for them covers the patched band's own.
//
// Graded with PEAQ (black box) on the tuning set, 1 gained 0.028, 0.010 and
// 0.003 over 0.25 in stereo at 32, 48 and 64 kbit/s, and 0.018 in mono at 24.
const LEAST_TONE: f64 = 1.0;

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
    let [mut phi01, mut phi02, mut phi12] = [Complex::default(); 3];
    let (mut phi11, mut phi22) = (0.0, 0.0);
    // Each sample's terms of phi01 and phi11 are those of phi12 and phi22
    // a sample later.
    let mut term12 = mul(x[1], conj(x[0]));
    let mut squares = [x[1].norm_sqr(), x[0].norm_sqr()];
    for x in x.windows(3) {
        let term01 = mul(x[2], conj(x[1]));
        phi01 = add(phi01, term01);
        phi02 = add(phi02, mul(x[2], conj(x[0])));
        phi12 = add(phi12, term12);
        phi11 += squares[0];
        phi22 += squares[1];
        term12 = term01;
        squares = [x[2].norm_sqr(), squares[0]];
    }
    let d = phi22 * phi11 - phi12.norm_sqr() / (1.0 + EPS_INV);
    let a1 = if d != 0.0 {
        scale(sub(mul(phi01, phi12), scale(phi02, phi11)), 1.0 / d)
    } else {
        Complex::default()
    };
    let a0 = if phi11 != 0.0 {
        scale(add(phi01, mul(a1, conj(phi12))), -1.0 / phi11)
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
    for x in x.windows(3) {
        energy += x[2].norm_sqr();
        residual += add(x[2], add(mul(a0, x[1]), mul(a1, x[0]))).norm_sqr();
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

/// The energy of a signal and that of its prediction's residual (see
/// [`prediction_energies`]).
type Energies = (f64, f64);

/// The levels of inverse filtering, `bs_invf_mode`.
const LEVELS: usize = 4;

/// The analysis of a channel's frame for its inverse filtering and noise
/// floors.
pub struct ChannelAnalysis<'a> {
    /// The frame's subband samples, from [`LEAD`] before its first, of
    /// [`WINDOW`] at least.
    x: &'a [[Complex; 64]],
    kx: usize,
    /// `α0` and `α1` of each subband below `kx`, as a decoder would find
    /// them over the frame.
    alphas: Vec<(Complex, Complex)>,
    /// For each subband of the SBR range, from `kx`, the subband below
    /// `kx` that the decoder patches to it, if any.
    sources: Vec<Option<usize>>,
    /// The chirp factors of each subband of the SBR range that each level
    /// sent for its noise band gives.
    chirps: Vec<[f64; LEVELS]>,
    /// For each subband of the SBR range, the energies over the frame of
    /// the original, and of the generated band by the level sent.
    frame: Vec<(Energies, [Energies; LEVELS])>,
}

impl<'a> ChannelAnalysis<'a> {
    /// The analysis of `x`, its decoder holding `state` from the frame
    /// before.
    pub fn new(x: &'a [[Complex; 64]], state: &InverseFiltering, bands: &BandTables) -> Self {
        assert!(x.len() >= WINDOW, "{} subband samples", x.len());
        let kx = bands.kx();
        // The decoder's covariances run over numTimeSlots * RATE + 6
        // samples of X_Low from tHFAdj before the frame (4.6.18.6.2).
        let span = FRAME + 6 + LEAD;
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
        let chirps = (bands.noise.windows(2).enumerate())
            .flat_map(|(band, borders)| {
                let chirps = std::array::from_fn(|level| state.chirp(band, level as u8));
                std::iter::repeat_n(chirps, borders[1] - borders[0])
            })
            .collect();
        let mut analysis = Self {
            x,
            kx,
            alphas,
            sources,
            chirps,
            frame: Vec::new(),
        };
        analysis.frame = (0..bands.m())
            .map(|k| {
                (
                    analysis.original(k),
                    std::array::from_fn(|level| analysis.generated(k, level)),
                )
            })
            .collect();
        analysis
    }

    /// The subband samples analyzed, from the frame's first.
    pub fn frame_samples(&self) -> &[[Complex; 64]] {
        &self.x[LEAD..]
    }

    /// The energies of the subband `k` of the SBR range as the decoder's HF
    /// generator makes it where `level` is sent, over the frame (4.6.18.6.3).
    fn generated(&self, k: usize, level: usize) -> Energies {
        let Some(p) = self.sources[k] else {
            return (0.0, 0.0);
        };
        let bw = self.chirps[k][level];
        let (a0, a1) = self.alphas[p];
        let (a0, a1) = (scale(a0, bw), scale(a1, bw * bw));
        // The low band's sample at the frame's subband sample l is x[l +
        // LEAD], back to l = -LEAD.
        let s = |l: usize| self.x[l][p];
        let generated: Vec<Complex> = (LEAD..FRAME + LEAD)
            .map(|i| add(s(i), add(mul(a0, s(i - 1)), mul(a1, s(i - 2)))))
            .collect();
        prediction_energies(&generated)
    }

    /// The energy of the original's subband `k` (from 0) over the frame, as
    /// [`Self::original`] gives it.
    fn energy(&self, k: usize) -> f64 {
        (self.x[..FRAME + LEAD].iter().skip(2))
            .map(|row| row[k].norm_sqr())
            .sum()
    }

    /// The energies of the original's subband `k` of the SBR range over the
    /// frame.
    fn original(&self, k: usize) -> Energies {
        let s: Vec<Complex> = self.x[..FRAME + LEAD]
            .iter()
            .map(|row| row[self.kx + k])
            .collect();
        prediction_energies(&s)
    }
}

/// The tones of the original and of the generated band, each as strong as
/// the noise beside it times the value, of the subbands `subbands` (from 0,
/// not `kx`) of the channels over the frame, where `level` is sent for
/// their noise band; none of the generated band where it is empty, its
/// energy below `faint` times the original's.
fn tones(
    channels: &[&ChannelAnalysis],
    subbands: std::ops::Range<usize>,
    level: u8,
    faint: f64,
) -> (f64, Option<f64>) {
    let (mut original, mut generated) = ((0.0, 0.0), (0.0, 0.0));
    for channel in channels {
        for k in subbands.start - channel.kx..subbands.end - channel.kx {
            let (o, generated_by) = channel.frame[k];
            let g = generated_by[usize::from(level)];
            original = (original.0 + o.0, original.1 + o.1);
            generated = (generated.0 + g.0, generated.1 + g.1);
        }
    }
    let empty = generated.0 < original.0 * faint;
    let generated = (!empty).then(|| tone(generated.0, generated.1));
    (tone(original.0, original.1), generated)
}

/// The energy of a generated band, against the original's, below which
/// [`tones`] takes it to be empty: 60 dB below.
//
// Spec gap: chelys's own. The encoder's subbands below kx hold what the
// QMF bank leaks of the original's high band, some 90 dB below it; where
// the core is silent, that is all the generated band holds, and its tone,
// measured whatever its level, can be strong. The core does not code it,
// so the decoder generates nothing there, and a tone of the original is
// missing; measured, it hid such tones, which were then not sent as
// sinusoids.
//
// The limit lies above that leakage, as the decoder's patch is empty wherever
// the core leaves the low band uncoded, which is not known here: of a tone
// at a band's edge of 0.0005 of full scale, over noise 52 to 70 dB below it
// in the low band, 10 to 30 dB were lost without its sinusoid. Over noise so
// far below a tone of 0.05, which the core does code, the patch raised to the
// tone's level gives noise about it in the sinusoid's place, at a level
// within 1 dB either way: neither is the tone in its place.
const FAINT_GENERATED: f64 = 1e-6;

/// [`FAINT_GENERATED`] for a band that the frame before sent a sinusoid in,
/// 10 dB higher, so that a steady tone over noise near the limit is not
/// sent as a sinusoid in one frame and left to the patch in the next: the
/// noise's energy changes by a few dB from frame to frame.
const HELD_FAINT_GENERATED: f64 = 1e-5;

/// The weakest tone, as strong as the noise beside it times the value, of
/// a band of high resolution of the original that is sent as a sinusoid
/// to add, and how many times `1 +` that of the generated band `1 +` the
/// original's must be (see [`missing_tones`]).
//
// Graded with PEAQ (black box) on the tuning set of 51 tracks at 44.1 kHz,
// stereo at 32, 48 and 64 kbit/s and mono at 24 and 32, the sinusoids
// moved the means by -0.002 to +0.001, every kind of music by 0.006 at
// most: music rarely has such a tone. Looser limits, (4, 2) and (2, 1.5)
// for a band that held one, lost up to 0.006; any distance of the tone
// from the band's middle (see [`MIDDLE_REACH`]) graded as these.
pub const MISSING_TONE: (f64, f64) = (8.0, 4.0);

/// [`MISSING_TONE`] for a band that the frame before sent a sinusoid in,
/// lower, so that a tone near the limits is not added and dropped from one
/// frame to the next.
pub const HELD_TONE: (f64, f64) = (4.0, 2.0);

/// For each band of high resolution of a channel, whether the original
/// holds a strong tone over the frame that the band generated with the
/// levels `modes` sent misses, so that it is sent as a sinusoid to add;
/// `held` those the frame before sent, and `table` the borders of the
/// frame's envelope bands.
///
/// Spec gap: 4.B.18.5 has the encoder assess "where a strong tonal
/// component will be missing after the HF generation", in each band of
/// high resolution, and does not say how. The tones are measured as for
/// the noise floors (see the module's spec gap), over the band's
/// subbands; a tone is missing where the original's is at least as strong
/// as the noise beside it times [`MISSING_TONE`]'s first value and `1 +`
/// it is its second value times `1 +` the generated band's, or
/// [`HELD_TONE`]'s where the frame before sent it.
///
/// The decoder turns the generated band down to the noise floor in all of
/// the envelope band that a sinusoid lies in, `S_Mapped` (4.6.18.7.2 and
/// 4.6.18.7.5), which at low resolution holds further bands of high
/// resolution. So the tone must be as strong, by the same first value,
/// against all else that the envelope band holds: a band of several tones is
/// better left to the patch, at its level, than sent as one of them.
///
/// The decoder adds the sinusoid in the band's middle, wherever the tone
/// lies, so that a tone further than [`MIDDLE_REACH`] from it is left to the
/// patch, which gives noise at its level; but where the patch is as good as
/// empty (see [`FAINT_GENERATED`]), the tone is sent, up to 1.2 kHz from its
/// place in the widest bands at 44.1 kHz: over a low band that the core
/// leaves silent, it would be lost.
pub fn missing_tones(
    channel: &ChannelAnalysis,
    modes: &[u8],
    bands: &BandTables,
    held: &[bool],
    table: &[usize],
) -> Vec<bool> {
    // Every subband, those beside the SBR range too: a tone just below kx
    // or just above k2 leaks into the range's edge bands.
    let energy: Vec<f64> = (0..bands.analyzed()).map(|k| channel.energy(k)).collect();
    (0..bands.n_high())
        .map(|i| {
            let (low, high) = (bands.high[i], bands.high[i + 1]);
            let band = (bands.noise.windows(2))
                .position(|w| w[0] <= low && low < w[1])
                .expect("a band of high resolution within a noise band");
            let ((least, ratio), faint) = if held.get(i) == Some(&true) {
                (HELD_TONE, HELD_FAINT_GENERATED)
            } else {
                (MISSING_TONE, FAINT_GENERATED)
            };
            let (original, generated) = tones(&[channel], low..high, modes[band], faint);
            let empty = generated.is_none();
            let generated = generated.unwrap_or(0.0);
            let envelope_band = (table.windows(2))
                .find(|w| w[0] <= low && low < w[1])
                .expect("a band of high resolution within an envelope band");
            let peak = strongest(&energy, low, high);
            original >= least
                && 1.0 + original >= ratio * (1.0 + generated)
                && (empty || peak.abs_diff((low + high) / 2) <= MIDDLE_REACH)
                && peaks_within(&energy, peak, low, high)
                && stands_out(&energy, peak, envelope_band[0]..envelope_band[1], least)
        })
        .collect()
}

/// The subbands from the middle of a band of high resolution, where the
/// decoder adds its sinusoid (4.6.18.7.2), that the original's tone may
/// lie at to be sent as one where the patch holds anything.
const MIDDLE_REACH: usize = 1;

/// Whether a tone in the subband `peak`, which its neighbours share, is at
/// least `least` times as strong as the rest of `subbands`, of `energy` (each
/// subband's over the frame, from 0): always where there is no rest, as in
/// the narrow bands beside a low `kx`.
fn stands_out(energy: &[f64], peak: usize, subbands: std::ops::Range<usize>, least: f64) -> bool {
    let (tone, rest) = tone_and_rest(energy, peak, subbands);
    tone >= least * rest.iter().sum::<f64>()
}

/// The energy of a tone in the subband `peak`, which its neighbours share,
/// and those of the rest of `subbands`, of `energy` (each subband's over the
/// frame, from 0).
fn tone_and_rest(energy: &[f64], peak: usize, subbands: std::ops::Range<usize>) -> (f64, Vec<f64>) {
    let (tone, rest): (Vec<usize>, Vec<usize>) = subbands.partition(|k| k.abs_diff(peak) <= 1);
    let of = |subbands: Vec<usize>| subbands.into_iter().map(|k| energy[k]);
    (of(tone).sum(), of(rest).collect())
}

/// Raises `q`, the noise floor scalefactor of each noise band of a channel,
/// to what each sinusoid of `harmonics` needs to keep the noise beside it,
/// `table` the borders of the frame's envelope bands.
///
/// Spec gap: 4.B.18.5 has the noise floor compare the original with the HF
/// generated signal, and does not say that the decoder turns that signal down
/// to the noise floor's level in an envelope band with a sinusoid (4.6.18.7.5):
/// the patch's own noise is lost there. With a noise floor `Q`, the sinusoid
/// gets `1 / (1 + Q)` of the envelope's energy and each other subband `2 * Q
/// / (1 + Q)`, half of it noise added and half the patch turned down. So `Q`
/// is at least half the original's energy in a subband beside the tone, over
/// the tone's: so little, as the tone [stands out](stands_out), that the noise
/// band's other envelope bands hardly change.
pub fn keep_noise_beside_sinusoids(
    channel: &ChannelAnalysis,
    harmonics: &[bool],
    bands: &BandTables,
    table: &[usize],
    q: &mut [f64],
) {
    for i in (0..harmonics.len()).filter(|&i| harmonics[i]) {
        let (low, high) = (bands.high[i], bands.high[i + 1]);
        let within = |borders: &[usize]| {
            (borders.windows(2))
                .position(|w| w[0] <= low && low < w[1])
                .expect("a band of high resolution within another")
        };
        let envelope_band = within(table);
        let energy: Vec<f64> = (0..high.max(table[envelope_band + 1]))
            .map(|k| channel.energy(k))
            .collect();
        let peak = strongest(&energy, low, high);
        let subbands = table[envelope_band]..table[envelope_band + 1];
        let (tone, rest) = tone_and_rest(&energy, peak, subbands);
        if !rest.is_empty() {
            let beside = rest.iter().sum::<f64>() / rest.len() as f64;
            let q = &mut q[within(&bands.noise)];
            *q = q.max(beside / (2.0 * tone));
        }
    }
}

/// The strongest of the subbands `low..high` of `energy`.
fn strongest(energy: &[f64], low: usize, high: usize) -> usize {
    (low..high)
        .max_by(|&a, &b| energy[a].total_cmp(&energy[b]))
        .expect("a band of a subband at least")
}

/// Whether `peak`, the strongest of the subbands `low..high` of `energy`
/// (each subband's over the frame, from 0), is not the edge of a stronger
/// subband outside the band, whose tone would then be another band's, or the
/// core's or beyond the SBR range.
fn peaks_within(energy: &[f64], peak: usize, low: usize, high: usize) -> bool {
    let stronger = |k: usize| energy.get(k).is_some_and(|&e| e > energy[peak]);
    let of_below = peak == low && low.checked_sub(1).is_some_and(stronger);
    let of_above = peak == high - 1 && stronger(high);
    !of_below && !of_above
}

/// The levels of inverse filtering of the noise bands of `channels`, sent
/// once for them all (as a coupled pair's are).
pub fn inverse_filtering(channels: &[&ChannelAnalysis], bands: &BandTables) -> Vec<u8> {
    (0..bands.n_q())
        .map(|band| {
            let mut best = (f64::INFINITY, 0);
            for mode in 0..LEVELS as u8 {
                let subbands = bands.noise[band]..bands.noise[band + 1];
                let (original, generated) = tones(channels, subbands, mode, FAINT_GENERATED);
                let generated = generated.unwrap_or(0.0);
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

/// The noise floor scalefactor `Q` of each noise band of a channel over the
/// frame, its band generated with the levels `modes` sent (see the module's
/// spec gap).
pub fn noise_floor(channel: &ChannelAnalysis, modes: &[u8], bands: &BandTables) -> Vec<f64> {
    (0..bands.n_q())
        .map(|band| {
            let subbands = bands.noise[band]..bands.noise[band + 1];
            let (original, generated) = tones(&[channel], subbands, modes[band], FAINT_GENERATED);
            let original = original.max(LEAST_TONE);
            match generated {
                None => 1.0 / original,
                Some(generated) if generated <= original => 0.0,
                Some(generated) => (generated / original - 1.0) / (1.0 + generated),
            }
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
                analysis.analyze(block.try_into().unwrap(), 64, &mut x);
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
        let channel = ChannelAnalysis::new(frame, &InverseFiltering::default(), t);
        let modes = inverse_filtering(&[&channel], t);
        let q = noise_floor(&channel, &modes, t);
        (modes, q)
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

    /// Tones patched up where the original is noise are given as much noise
    /// as [`LEAST_TONE`] asks, all that brings them to a tone as strong as
    /// the noise beside it; noise over a silent low band, whose generated
    /// band is empty, is given as much; and silence over one, none.
    #[test]
    fn noise_is_added_where_the_generated_band_has_none() {
        let t = tables();
        let len = 64 * 64;
        let white = noise(len, 8);
        for low in [tones_and_noise(len), vec![0.0; len]] {
            let (low, mut x) = (analyze(&low), analyze(&white));
            for (row, low) in x.iter_mut().zip(&low) {
                row[..t.kx()].copy_from_slice(&low[..t.kx()]);
            }
            let frame = &x[20..20 + WINDOW];
            let channel = ChannelAnalysis::new(frame, &InverseFiltering::default(), &t);
            let q = noise_floor(&channel, &vec![0; t.n_q()], &t);
            assert!(q.iter().all(|q| (0.8..=1.0).contains(q)), "{q:?}");
        }
        let silence = vec![0.0; len];
        let (_, q) = estimate(&silence, &silence, &t);
        assert!(q.iter().all(|&q| q == 0.0), "{q:?}");
    }

    /// The bands of high resolution in which a frame whose subbands below
    /// `kx` are `low` and above it `high` has a tone the patch lacks, its
    /// envelopes of high resolution.
    fn missing(low: &[f64], high: &[f64], t: &BandTables) -> Vec<bool> {
        missing_at(low, high, t, &t.high)
    }

    /// As [`missing`], the borders of its envelope bands `table`.
    fn missing_at(low: &[f64], high: &[f64], t: &BandTables, table: &[usize]) -> Vec<bool> {
        let (low, mut x) = (analyze(low), analyze(high));
        for (row, low) in x.iter_mut().zip(&low) {
            row[..t.kx()].copy_from_slice(&low[..t.kx()]);
        }
        let frame = &x[20..20 + WINDOW];
        let channel = ChannelAnalysis::new(frame, &InverseFiltering::default(), t);
        let modes = inverse_filtering(&[&channel], t);
        missing_tones(&channel, &modes, t, &[], table)
    }

    /// Noise with a tone at the centre of subband `k`.
    fn noise_and_tone(len: usize, k: usize) -> Vec<f64> {
        let white = noise(len, 8);
        (0..len)
            .map(|n| (TAU * (k as f64 + 0.5) / 128.0 * n as f64).sin() + white[n])
            .collect()
    }

    /// A tone at the middle of a band of high resolution, over noise
    /// patched up from noise, is missing there and only there; noise alone
    /// misses none; a tone at the edge of a band, two subbands from its
    /// middle, is not sent, in it or in the band below, which it leaks
    /// into.
    #[test]
    fn a_tone_at_a_bands_middle_that_the_patch_lacks_is_missing() {
        let t = tables();
        let len = 64 * 64;
        let low = noise(len, 7);
        let band = t.high.iter().position(|&k| k == 39).unwrap();
        assert_eq!(t.high[band + 1], 43);
        let flags = missing(&low, &noise_and_tone(len, 41), &t);
        let expected: Vec<bool> = (0..t.n_high()).map(|i| i == band).collect();
        assert_eq!(flags, expected);
        assert!(!missing(&low, &noise(len, 8), &t).contains(&true));
        assert!(!missing(&low, &noise_and_tone(len, 39), &t).contains(&true));
    }

    /// Two tones alike, at the middles of the two bands of high resolution
    /// of one band of low resolution, are both missing in envelopes of high
    /// resolution, and neither in those of low resolution, where either's
    /// sinusoid would take the other's band; one of them alone is missing in
    /// both.
    #[test]
    fn a_tone_beside_another_in_its_envelope_band_is_not_missing() {
        let t = tables();
        let len = 64 * 64;
        let low = noise(len, 7);
        let pair = (t.low.windows(2))
            .find_map(|w| {
                let i = t.high.iter().position(|&k| k == w[0])?;
                let wide = |i: usize| t.high[i + 1] - t.high[i] >= 4;
                (t.high.get(i + 2) == Some(&w[1]) && wide(i) && wide(i + 1)).then_some([i, i + 1])
            })
            .expect("a band of low resolution of two wide ones");
        let tone = |i: usize| tone_at(len, ((t.high[i] + t.high[i + 1]) / 2) as f64 + 0.5);
        let [a, b] = pair.map(tone);
        let both: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
        let found = |high: &[f64], table: &[usize]| {
            let flags = missing_at(&low, high, &t, table);
            pair.map(|i| flags[i])
        };
        assert_eq!(found(&both, &t.high), [true, true]);
        assert_eq!(found(&both, &t.low), [false, false]);
        for table in [&t.high, &t.low] {
            assert_eq!(found(&a, table), [true, false]);
        }
    }

    /// A tone at the middle of any band of high resolution, over a silent
    /// low band, is missing in envelopes of either resolution, in the
    /// narrowest bands too, which it and what it leaks into fill: at the SBR
    /// range of the lowest rates, whose first bands of low resolution are of
    /// 2 and 3 subbands.
    #[test]
    fn a_tone_alone_is_missing_in_the_narrowest_bands() {
        let t = tables_from(44_100, 2, 17, 51);
        assert_eq!(t.low[..3], [17, 19, 22]);
        let len = 64 * 64;
        for band in 0..t.n_high() {
            let middle = (t.high[band] + t.high[band + 1]) / 2;
            let input: Vec<f64> = (0..len)
                .map(|n| 0.1 * (TAU * (middle as f64 + 0.5) / 128.0 * n as f64).sin())
                .collect();
            for table in [&t.high, &t.low] {
                assert!(
                    missing_at(&input, &input, &t, table)[band],
                    "{middle}, {table:?}"
                );
            }
        }
    }

    /// A sinusoid's noise band is given the noise that the patch, turned down
    /// beside it, no longer brings, a larger noise floor kept, and the others
    /// none; and it is given none where its envelope band holds nothing
    /// beside the tone.
    #[test]
    fn a_sinusoids_band_keeps_the_noise_beside_it() {
        let t = tables();
        let len = 64 * 64;
        let x = analyze(&noise_and_tone(len, 41));
        let frame = &x[20..20 + WINDOW];
        let channel = ChannelAnalysis::new(frame, &InverseFiltering::default(), &t);
        let band = t.high.iter().position(|&k| k == 39).unwrap();
        let harmonics: Vec<bool> = (0..t.n_high()).map(|i| i == band).collect();
        let noise_band = t.noise.iter().rposition(|&k| k <= 39).unwrap();
        let raised = |table: &[usize], q: f64| {
            let mut q = vec![q; t.n_q()];
            keep_noise_beside_sinusoids(&channel, &harmonics, &t, table, &mut q);
            q
        };
        let q = raised(&t.low, 0.0);
        // Of the tone's energy, spread over its 3 subbands, a subband of the
        // noise.
        let energy = |k| channel.energy(k);
        let expected = energy(38) / (energy(40) + energy(41) + energy(42)) / 2.0;
        assert!(
            (0.4..2.5).contains(&(q[noise_band] / expected)),
            "{q:?}, {expected}"
        );
        assert!(q[noise_band] < 0.1);
        assert!(
            (0..t.n_q()).all(|b| b == noise_band || q[b] == 0.0),
            "{q:?}"
        );
        assert_eq!(raised(&t.low, 0.5), vec![0.5; t.n_q()]);
        assert_eq!(raised(&[t.kx(), 40, 43, t.k2], 0.0)[noise_band], 0.0);
    }

    /// The tables at `fs` with `freq_scale` whose SBR range is `kx..k2`.
    fn tables_from(fs: u32, freq_scale: u8, kx: usize, k2: usize) -> BandTables {
        let params = |start_freq, stop_freq| BandParameters {
            start_freq,
            stop_freq,
            freq_scale,
            alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
            xover_band: 0,
            noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
        };
        (0..16)
            .flat_map(|start| (0..14).map(move |stop| params(start, stop)))
            .filter_map(|p| BandTables::new(fs, p).ok())
            .find(|t| t.kx() == kx && t.high[t.n_high()] == k2)
            .expect("such tables")
    }

    /// A tone `k` subbands up (subband `m` centred at `m + 0.5`), and a
    /// little noise.
    fn tone_at(len: usize, k: f64) -> Vec<f64> {
        let white = noise(len, 9);
        (0..len)
            .map(|n| (TAU * k / 128.0 * n as f64).sin() + 0.02 * white[n])
            .collect()
    }

    /// A tone just below `kx`, in the core, or just above `k2`, beyond the
    /// SBR range, leaks into the range's edge band, and is not sent as a
    /// sinusoid there, where the band is narrow enough for its middle to
    /// be within reach of its edge, as at the SBR ranges chosen by default.
    #[test]
    fn a_tone_beside_the_sbr_range_is_not_missing() {
        let len = 64 * 64;
        let cases = [
            (44_100, 3, 21, 55),
            (44_100, 2, 17, 47),
            (48_000, 3, 17, 49),
        ];
        let mut edges = 0;
        for (fs, freq_scale, kx, k2) in cases {
            let t = tables_from(fs, freq_scale, kx, k2);
            let middle = |i: usize| (t.high[i] + t.high[i + 1]) / 2;
            let below = (middle(0) - kx <= MIDDLE_REACH).then_some(kx as f64 - 0.15);
            let top = t.n_high() - 1;
            let above = (k2 - 1 - middle(top) <= MIDDLE_REACH).then_some(k2 as f64 + 0.15);
            for k in below.into_iter().chain(above) {
                edges += 1;
                let input = tone_at(len, k);
                let flags = missing(&input, &input, &t);
                assert!(!flags.contains(&true), "{fs} Hz, a tone at {k}: {flags:?}");
            }
        }
        assert!(edges >= 4, "{edges} edges");
    }

    /// A tone at the middle of a band of high resolution over a silent
    /// low band, which the bank's leakage alone fills, is missing. (Bands
    /// that hold only that leakage, 90 dB below the tone, may be sent
    /// sinusoids too, at their level.)
    #[test]
    fn a_tone_over_a_silent_low_band_is_missing() {
        let t = tables();
        let band = t.high.iter().position(|&k| k == 39).unwrap();
        let len = 64 * 64;
        let input: Vec<f64> = (0..len)
            .map(|n| 0.25 * (TAU * 41.5 / 128.0 * n as f64).sin())
            .collect();
        assert!(missing(&input, &input, &t)[band]);
    }

    /// Over noise in the low band about 60 dB below it, a tone at a band's
    /// edge is missing in a frame after one that sent it, and left to the
    /// patch in one after one that did not, until the noise is well below or
    /// above that.
    #[test]
    fn a_tone_at_a_bands_edge_is_held_near_the_limit_of_an_empty_patch() {
        let t = tables();
        let band = t.n_high() - 1;
        let len = 64 * 64;
        let tone: Vec<f64> = (0..len)
            .map(|n| (TAU * (t.high[band] as f64 + 0.5) / 128.0 * n as f64).sin())
            .collect();
        let found = |gain: f64, held: bool| {
            let low: Vec<f64> = noise(len, 5).iter().map(|x| gain * x).collect();
            let (low, mut x) = (analyze(&low), analyze(&tone));
            for (row, low) in x.iter_mut().zip(&low) {
                row[..t.kx()].copy_from_slice(&low[..t.kx()]);
            }
            let frame = &x[20..20 + WINDOW];
            let channel = ChannelAnalysis::new(frame, &InverseFiltering::default(), &t);
            let modes = inverse_filtering(&[&channel], &t);
            let held = vec![held; t.n_high()];
            missing_tones(&channel, &modes, &t, &held, &t.high)[band]
        };
        // The noise's energy in the generated band, against the tone's.
        let energy = |x: &[f64], k: std::ops::Range<usize>| -> f64 {
            let x = analyze(x);
            (x[20 + LEAD..20 + LEAD + FRAME].iter())
                .flat_map(|row| row[k.clone()].iter().map(|x| x.norm_sqr()))
                .sum()
        };
        let sources = t.high[band] - t.kx()..t.high[band + 1] - t.kx();
        let one = energy(&noise(len, 5), sources) / energy(&tone, t.high[band]..t.high[band + 1]);
        let at = |db: f64| (10f64.powf(db / 10.0) / one).sqrt();
        assert_eq!(
            [false, true].map(|held| found(at(-55.0), held)),
            [false, true]
        );
        assert_eq!(
            [false, true].map(|held| found(at(-70.0), held)),
            [true, true]
        );
        assert_eq!(
            [false, true].map(|held| found(at(-45.0), held)),
            [false, false]
        );
    }

    /// Over a silent low band, a faint tone is missing wherever it lies in
    /// its band; over noise there, at the band's edge, it is left to the
    /// patch.
    #[test]
    fn a_tone_at_a_bands_edge_is_missing_over_a_silent_low_band_alone() {
        let t = tables();
        let band = t.n_high() - 1;
        let (low, middle) = (t.high[band], (t.high[band] + t.high[band + 1]) / 2);
        assert!(middle - low > MIDDLE_REACH);
        let len = 64 * 64;
        let faint: Vec<f64> = (0..len)
            .map(|n| 0.001 * (TAU * (low as f64 + 0.5) / 128.0 * n as f64).sin())
            .collect();
        assert!(missing(&faint, &faint, &t)[band]);
        assert!(!missing(&noise(len, 5), &faint, &t)[band]);
    }
}

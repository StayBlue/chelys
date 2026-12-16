// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The choice of every scalefactor band's step, which shapes the
//! quantization noise within a channel's bits, in the place of the outer
//! iteration loop of Annex C (clause C.7.4.1, figure C.7).

use std::f64::consts::LN_2;
use std::ops::Range;
use std::sync::OnceLock;

use super::inner::{self, CodedBand, Counting};
use crate::channel::FRAME_LINES;
use crate::noiseless::scalefactors;
use crate::scalefactor_bands::{GroupBands, MAX_BANDS, first_band_above};

/// The most that two scalefactors may differ by: the largest difference
/// that the scalefactor codebook codes (Table A.1).
pub const MAX_DIFFERENCE: u8 = 60;

/// The power of a band's `xmin` that its noise follows (see
/// [`choose_steps`]).
const ALLOWANCE_POWER: f64 = 0.5;

/// The power of a band's count of lines that its noise's weight grows with
/// (see [`choose_steps`]).
const LINES_POWER: f64 = 0.5;

/// The share of its energy that a band is to keep, and how many times as
/// much as noise the energy it lacks costs (see [`choose_steps`]).
const KEPT_ENERGY: f64 = 0.75;
const LACK_COST: f64 = 15.0;

/// The frequencies, in Hz, of the treble bands whose `xmin` is lowered; by
/// how much, in dB, besides what the threshold in quiet below them is; and
/// the ratio to the energy of a band's lines down to which it is (see
/// [`choose_steps`]).
const TREBLE: Range<f64> = 15_000.0..19_000.0;
const TREBLE_LOWERED_DB: f64 = 20.0;
const TREBLE_ALLOWANCE: f64 = 32.0;

/// The least that a band's `xmin` is taken as: far below the energy of any
/// noise the quantizer makes.
const LEAST_ALLOWANCE: f64 = 1e-9;

/// The steps tried for each band at a shift: this many finer and coarser
/// than the one its weight asks for.
const REACH: usize = 6;
const TRIED: usize = 2 * REACH + 1;

/// The bits that a channel may leave without another coding being counted:
/// this many, or a [`SLACK_SHARE`]th of those available where that is less.
const SLACK_BITS: u32 = 32;
const SLACK_SHARE: u32 = 16;

/// How closely a shift is searched, in steps. With half the slack and 0.1
/// steps, the encoder took 9% more instructions at 128 kbit/s, and graded
/// within 0.001.
const RESOLUTION: f64 = 0.25;

/// The codings counted at most, where one of them fits.
const MAX_COUNTS: usize = 10;

/// The bits that a channel's sections are taken to cost for each band with
/// lines, before they are counted.
const SECTION_BITS_PER_BAND: u32 = 2;

/// The most, in bits, that leaving any band without lines costs at the
/// finest shift searched: finite in `f32`, with the sum of a channel's
/// bands, so that only what cannot be coded costs infinity, and what is
/// dear never as much.
const DEAREST_HOLE: f64 = 1e30;

/// Sets the scalefactors of `counting` so that its bands' steps give the
/// least noise, each band's weighed by its allowed distortion `xmin`, in
/// the bits available, and gives the common step to quantize the lines
/// from; or `None` where no line can be coded, or the lines do not fit
/// however coarse their steps.
///
/// The steps are those that minimize
///
/// `sum(w(sb) * error_energy(sb)) + b / p`
///
/// over the scalefactor bands `sb`, where `b` is the bits of the lines,
/// each band's in its best codebook, and of the scalefactors, each sent as
/// its difference from the last sent, and `p` is the weighted noise that a
/// bit is worth. Of the bands' steps in order, what a band's scalefactor
/// costs depends on the last sent only, so the least is found band by
/// band, as the least cost of each scalefactor that may have been sent
/// last (dynamic programming). `p` is then searched for the finest steps
/// that fit the bits available once the channel's sections are counted
/// with them.
///
/// Spec reading: this deliberately departs from figure C.7, whose outer
/// loop starts from one step for every band, finds the finest that fits,
/// amplifies each band whose distortion exceeds its `xmin` by one step, and
/// repeats. The bits of the scalefactors are counted there, but not weighed
/// in the choice of the bands to amplify: at 64 kbit/s their differences
/// take a large part of a channel's bits, and each band amplified coarsens
/// the others, without a way back. Nor, short of bits, does it stop at a
/// good compromise: it holds every band to its `xmin` alike. The bitstream
/// is as valid with any scalefactors whose differences the codebook codes,
/// and `xmin`, the distortion (clause C.7.4.3) and the quantizer are Annex
/// C's.
///
/// Spec gap: Annex C gives no measure of how bad noise above its allowance
/// is. Chosen by grades:
///
/// - `w = n^(1/2) / xmin^(1/2)`, for a band of `n` lines. With lines enough
///   coded, the least is then where each band's noise is in proportion to
///   `n^(1/2) * xmin^(1/2)`: it follows the allowance, less closely than in
///   proportion to it. A power of `xmin` of 0.65 graded as well, but left
///   the noise of tones and sweeps 3 to 7 dB higher; 0.8 and `n^(1/4)`
///   graded lower.
/// - Energy that a band lacks is heard as more than noise of that energy:
///   what its lines as decoded, divided by [`KEPT_ENERGY`], fall short of
///   its energy costs [`LACK_COST`] times as much as distortion, besides
///   the distortion it is. A band left without lines costs 16 times its
///   energy so. Coarse steps always lose some energy, as more lines are
///   rounded down than up; counted from the first loss on, every band asks
///   for finer steps than its noise does.
/// - Where the model lowers the threshold in quiet, as the signal may be
///   played louder than step 11 of clause C.1.4 takes it to be, it keeps
///   that of the partitions from about 15 kHz up (see
///   [`Quiet`](crate::psychoacoustic::Quiet)), so that they ask for no
///   bits. With bits to spare, such bands would still never be worth one
///   here, where one step for all bands coded them. The `xmin` of the bands
///   of [`TREBLE`] is lowered by as much and [`TREBLE_LOWERED_DB`] more, but
///   to no less than [`TREBLE_ALLOWANCE`] times the band's energy, 15 dB
///   above it. Lowered by 20 dB at every rate, four quiet tracks lost
///   treble from 15 kHz up at 192 kbit/s; by 40 at every rate, the quietest
///   took its bits from the rest at 64 kbit/s, and graded 0.46 lower.
///
/// Graded with PEAQ (GstPEAQ 0.6.1, black box), on the tuning set of 51
/// tracks of 9 kinds of music at 44.1 kHz in stereo, the means rose over
/// the outer loop's from -3.173, -0.706 and -0.095 to -2.774, -0.454 and
/// -0.006 at 64, 128 and 192 kbit/s, better on 51, 51 and 49 tracks, and in
/// mono at 64 kbit/s by 0.496, on all 51; of them, at 128 kbit/s, on 15 of
/// the tracks, the cost of the energy lacking gave 0.02, and 0.07 at 64.
/// One `p` for both channels of a pair, in place of their shares of its
/// bits, changed the means of those 15 by -0.028, 0.012 and 0.032.
///
/// The steps of a band that are tried are those within [`REACH`] of the
/// step at which, for lines of many levels, a bit buys `p` (see
/// [`Band::step`]), or, where the scalefactors of two bands could not
/// differ by as much, the nearest that can be sent (see [`connect`]).
pub fn choose_steps(counting: &mut Counting<'_>, xmin: &[[f64; MAX_BANDS]]) -> Option<u8> {
    let mut search = Search::new(counting, xmin);
    if search.bands.is_empty() {
        return None;
    }
    let available = counting.available_bits();
    let estimate = inner::estimated_shift(
        counting,
        (search.bands.iter()).map(|band| (band.lines.clone(), band.step)),
    );
    let slack = SLACK_BITS.min(available / SLACK_SHARE);
    let mut shifts = Shifts::new(&search.bands, estimate.shift, estimate.bits_per_step, slack);
    // The channel's bits besides those of its lines and scalefactors.
    let mut other = estimate.field_bits + SECTION_BITS_PER_BAND * search.bands.len() as u32;
    // The finest shift counted that does not fit, and the coding kept: the
    // one at the finest shift that does, with its bits.
    let mut over = None;
    let mut kept: Option<(f64, u32, Vec<Option<u8>>)> = None;
    let mut stride = RESOLUTION;
    for counts in 0.. {
        if counts >= MAX_COUNTS && kept.is_some() {
            break;
        }
        let wanted = available.saturating_sub(other);
        let mut shift = shifts.fitting(wanted, |shift| search.choose(shift, counting));
        match (over, kept.as_ref().map(|kept| kept.0)) {
            (None, Some(fits)) if shift >= fits => break,
            (Some(over), Some(fits)) => {
                if fits - over <= RESOLUTION {
                    break;
                }
                if shift <= over || shift >= fits {
                    shift = (over + fits) / 2.0;
                }
            }
            (Some(over), None) if shift <= over || counts >= MAX_COUNTS / 2 => {
                if over >= shifts.coarsest {
                    return None;
                }
                shift = (over + stride).min(shifts.coarsest);
                stride *= 2.0;
            }
            _ => {}
        }
        let predicted = search.choose(shift, counting);
        let gain = search.set_scalefactors(counting);
        let Some(bits) = counting.bits_at(gain) else {
            over = Some(shift);
            continue;
        };
        other = bits.saturating_sub(predicted);
        if bits > available {
            over = Some(shift);
            continue;
        }
        kept = Some((shift, bits, search.steps.clone()));
        if available - bits <= slack {
            break;
        }
    }
    search.steps = kept?.2;
    Some(search.set_scalefactors(counting))
}

/// A scalefactor band with lines that some step codes.
struct Band {
    group: usize,
    sfb: usize,
    lines: Range<usize>,
    /// The finest step at which its lines can be coded, and the finest at
    /// which they are all zero.
    finest: u8,
    zero: u8,
    /// What a unit of its distortion costs, in bits at a shift of 0, and
    /// what leaving it without lines does.
    weight: f64,
    hole: f64,
    /// The energy of its lines, each weighed as its error is.
    energy: f64,
    /// The step at which a bit spent on it lowers its cost by 1 bit at a
    /// shift of 0, as if its lines had many levels: as each bit for each of
    /// `n` lines lowers their distortion `D` by 6 dB, that is where
    /// `w * D = n / (2 * ln(2))`, with `D` as
    /// [`estimated_step`](inner::estimated_step) has it.
    step: f64,
    /// Where its steps from `finest` lie in [`Search::trials`].
    trials: usize,
}

impl Band {
    /// What its lines cost as `coded`, at a shift of 0.
    fn cost(&self, coded: &CodedBand) -> f64 {
        let lack = (self.energy - coded.energy / KEPT_ENERGY).max(0.0);
        self.weight * (coded.distortion + LACK_COST * lack)
    }
}

/// A band's lines quantized at a step: what their distortion costs, at a
/// shift of 0, and their bits in their best codebook.
#[derive(Clone, Copy)]
struct Trial {
    cost: f64,
    bits: u32,
}

/// The least costs of the codings of the bands up to one of them, in bits,
/// less the least of them all, by the step of the last band with lines.
struct Stage {
    /// Where the costs of the steps from `first` lie in [`Search::costs`].
    costs: Range<usize>,
    first: usize,
    /// The cost without lines in any band yet.
    none: f32,
    /// The band's steps tried, what its lines cost at each and what leaving
    /// it without lines does, less the least of them all.
    tried: Tried,
    lines: [f32; TRIED],
    hole: f32,
}

/// The steps tried for a band at a shift, from `low` to `high`, at most
/// [`TRIED`] of them.
#[derive(Clone, Copy)]
struct Tried {
    low: usize,
    high: usize,
    /// The coarsest step at which the band has lines.
    coarsest: usize,
    /// The finest and the coarsest step tried for any band after it, or
    /// `usize::MAX` and 0 after the last.
    to_come: (usize, usize),
}

/// The search of the steps of a channel's bands that cost the least.
///
/// The bits' worth `p` (see [`choose_steps`]) is given as a shift: the
/// number of steps by which it coarsens every band, in proportion to
/// `2^(3/8 * shift)`, as the distortion of lines of many levels grows with
/// the step.
struct Search {
    bands: Vec<Band>,
    /// Each band's lines at each step, once tried.
    trials: Vec<Option<Trial>>,
    quantized: [i32; FRAME_LINES],
    tried: Vec<Tried>,
    stages: Vec<Stage>,
    costs: Vec<f32>,
    /// The step chosen last for each band, or `None` without lines.
    steps: Vec<Option<u8>>,
    /// The shift they were chosen at, and the bits they take.
    chosen: Option<(f64, u32)>,
}

impl Search {
    fn new(counting: &Counting<'_>, xmin: &[[f64; MAX_BANDS]]) -> Self {
        let mut bands = Vec::new();
        let mut trials = 0;
        let lines = counting.lines();
        let lowered_db = TREBLE_LOWERED_DB + counting.quiet_lowered_db();
        let lowering = 10f64.powf(-lowered_db / 10.0);
        for (g, (start, group)) in counting.groups().enumerate() {
            let band_above =
                |hz| first_band_above(counting.sampling_frequency(), group.transform(), hz);
            let treble = band_above(TREBLE.start)..band_above(TREBLE.end);
            for sfb in 0..group.num_swb() {
                let range = range(start, group, sfb);
                let (mut energy, mut roots) = (0.0, 0.0);
                let weighted = lines.spectrum()[range.clone()]
                    .iter()
                    .zip(&lines.weights()[range.clone()]);
                for (x, weight) in weighted {
                    energy += x * x * weight;
                    roots += x.abs().sqrt() * weight;
                }
                if energy == 0.0 {
                    continue;
                }
                let (finest, zero) = (
                    lines.finest_step(range.clone()),
                    lines.zero_step(range.clone()),
                );
                if zero <= finest {
                    continue;
                }
                let mut allowed = xmin[g][sfb];
                if treble.contains(&sfb) {
                    let lowered = allowed * lowering;
                    allowed = allowed.min(TREBLE_ALLOWANCE * energy).max(lowered);
                }
                let n = range.len() as f64;
                let weight =
                    n.powf(LINES_POWER) / allowed.max(LEAST_ALLOWANCE).powf(ALLOWANCE_POWER);
                bands.push(Band {
                    group: g,
                    sfb,
                    lines: range,
                    finest,
                    zero,
                    weight,
                    hole: weight * energy * (1.0 + LACK_COST),
                    energy,
                    step: inner::estimated_step(roots, n / (2.0 * LN_2 * weight)),
                    trials,
                });
                trials += usize::from(zero - finest);
            }
        }
        Self {
            steps: vec![None; bands.len()],
            tried: Vec::with_capacity(bands.len()),
            stages: Vec::with_capacity(bands.len()),
            bands,
            trials: vec![None; trials],
            quantized: [0; FRAME_LINES],
            costs: Vec::new(),
            chosen: None,
        }
    }

    /// The lines of band `k` at `step`.
    fn trial(&mut self, k: usize, step: usize, counting: &Counting<'_>) -> Trial {
        let band = &self.bands[k];
        *self.trials[band.trials + step - usize::from(band.finest)].get_or_insert_with(|| {
            let quantized = &mut self.quantized[..band.lines.len()];
            let coded = (counting.lines()).coded_at(step as u8, band.lines.clone(), quantized);
            Trial {
                cost: band.cost(&coded),
                bits: coded.bits,
            }
        })
    }

    /// Chooses the steps of the least cost at `shift` into `steps`, and
    /// gives the bits of their lines and scalefactors.
    fn choose(&mut self, shift: f64, counting: &Counting<'_>) -> u32 {
        if let Some((_, bits)) = self.chosen.filter(|&(chosen, _)| chosen == shift) {
            return bits;
        }
        // The cost in bits at `shift` of one at a shift of 0.
        let scale = (-3.0 / 8.0 * shift).exp2();
        let lengths = difference_lengths();
        self.tried.clear();
        self.tried.extend(self.bands.iter().map(|band| {
            let (finest, coarsest) = (usize::from(band.finest), usize::from(band.zero) - 1);
            let asked = (band.step + shift).round().clamp(0.0, 255.0) as usize;
            let high = (asked + REACH).clamp(finest, coarsest);
            let low = (asked.min(high).saturating_sub(REACH)).clamp(finest, high);
            Tried {
                low,
                high,
                coarsest,
                to_come: (usize::MAX, 0),
            }
        }));
        connect(self.tried.iter_mut());
        connect(self.tried.iter_mut().rev());
        let mut to_come = (usize::MAX, 0);
        for tried in self.tried.iter_mut().rev() {
            tried.to_come = to_come;
            to_come = (to_come.0.min(tried.low), to_come.1.max(tried.high));
        }
        self.stages.clear();
        self.costs.clear();
        for k in 0..self.bands.len() {
            let tried = self.tried[k];
            let Tried { low, high, .. } = tried;
            // Less the least of them, so that the differences of a few bits
            // are not lost in `f32` where every one is dear.
            let hole = self.bands[k].hole * scale;
            let mut costs = [f64::INFINITY; TRIED];
            for (step, cost) in (low..=high).zip(&mut costs) {
                let trial = self.trial(k, step, counting);
                *cost = trial.cost * scale + f64::from(trial.bits);
            }
            let base = costs.iter().fold(hole, |a, &b| if b < a { b } else { a });
            let lines = costs.map(|cost| (cost - base) as f32);
            let hole = (hole - base) as f32;
            let (before, before_first, before_none) = match self.stages.last() {
                Some(stage) => (stage.costs.clone(), stage.first, stage.none),
                None => (0..0, 0, 0.0),
            };
            // The steps that may be the last sent after the band: those
            // before it, where it is left without lines, and its own.
            let (first, last) = if before.is_empty() {
                (low, high)
            } else {
                let last = before_first + before.len() - 1;
                (before_first.min(low), last.max(high))
            };
            let start = self.costs.len();
            let end = start + last + 1 - first;
            self.costs.resize(end + TRIED, f32::INFINITY);
            let (old, new) = self.costs.split_at_mut(start);
            let old = &old[before];
            // The least cost to reach each step tried with its scalefactor
            // sent: the first sent is the `global_gain`, a difference of 0.
            let mut reached = [before_none + lengths[NO_DIFFERENCE]; TRIED];
            for (last, &cost) in (before_first..).zip(old) {
                let lengths = lengths[NO_DIFFERENCE + low - last..][..TRIED]
                    .first_chunk::<TRIED>()
                    .expect("as many");
                for (reached, length) in reached.iter_mut().zip(lengths) {
                    *reached = least(*reached, cost + length);
                }
            }
            if !old.is_empty() {
                for (new, cost) in new[before_first - first..].iter_mut().zip(old) {
                    *new = cost + hole;
                }
            }
            let own = new[low - first..].iter_mut().zip(&reached).zip(&lines);
            for ((new, reached), lines) in own {
                *new = least(*new, reached + lines);
            }
            self.costs.truncate(end);
            let new = &mut self.costs[start..];
            let none = before_none + hole;
            let best = new.iter().fold(none, |a, &b| least(a, b));
            for cost in new.iter_mut() {
                *cost -= best;
            }
            let needed = needed(new, first, tried.to_come);
            self.stages.push(Stage {
                costs: start + needed.start..start + needed.end,
                first: first + needed.start,
                none: none - best,
                tried,
                lines,
                hole,
            });
        }
        let bits = self.trace_back();
        self.chosen = Some((shift, bits));
        bits
    }

    /// Follows the least cost after the last band back to the first, into
    /// `steps`; gives the bits of the lines and scalefactors.
    fn trace_back(&mut self) -> u32 {
        let lengths = difference_lengths();
        let mut bits = 0;
        self.steps.fill(None);
        let mut sent = None;
        if let Some(last) = self.stages.last() {
            let mut best = last.none;
            for (step, &cost) in (last.first..).zip(&self.costs[last.costs.clone()]) {
                if cost < best {
                    (best, sent) = (cost, Some(step));
                }
            }
        }
        for k in (0..self.bands.len()).rev() {
            // Without lines in any band up to this one.
            let Some(step) = sent else { break };
            let stage = &self.stages[k];
            if !(stage.tried.low..=stage.tried.high).contains(&step) {
                continue;
            }
            let (costs, first, none) = match k.checked_sub(1).map(|k| &self.stages[k]) {
                Some(before) => (&self.costs[before.costs.clone()], before.first, before.none),
                None => (&[][..], 0, 0.0),
            };
            let mut length = lengths[NO_DIFFERENCE];
            let (mut reached, mut from) = (none + length, None);
            let mut without = f32::INFINITY;
            for (last, &before) in (first..).zip(costs) {
                let difference = lengths[NO_DIFFERENCE + step - last];
                if before + difference < reached {
                    (reached, from, length) = (before + difference, Some(last), difference);
                }
                if last == step {
                    without = before + stage.hole;
                }
            }
            if without <= reached + stage.lines[step - stage.tried.low] {
                continue;
            }
            let band = &self.bands[k];
            let trial = self.trials[band.trials + step - usize::from(band.finest)]
                .expect("a step that was tried");
            self.steps[k] = Some(step as u8);
            bits += trial.bits + length as u32;
            sent = from;
        }
        bits
    }

    /// Sets the scalefactors of `counting` to the steps chosen last, and
    /// gives the common step: the coarsest of them and of those at which
    /// the bands without lines quantize to zero.
    fn set_scalefactors(&self, counting: &mut Counting<'_>) -> u8 {
        let steps = || (self.bands.iter().zip(&self.steps)).map(|(b, s)| s.unwrap_or(b.zero));
        let gain = steps().max().unwrap_or(0);
        for scalefactors in &mut counting.scalefactors {
            scalefactors.fill(0);
        }
        for (band, step) in self.bands.iter().zip(steps()) {
            counting.scalefactors[band.group][band.sfb] = gain - step;
        }
        gain
    }
}

/// The lines of band `sfb` of a `group` whose first line is `start`.
fn range(start: usize, group: GroupBands, sfb: usize) -> Range<usize> {
    let band = group.band(sfb);
    start + band.start..start + band.end
}

/// Makes the bands of `tried`, taken in order, fit to be sent together: where
/// no step tried for a band lies within [`MAX_DIFFERENCE`] of the last sent,
/// as many are tried for it instead from the finest that does, if the band has
/// lines there: it has few levels there, and a step or two coarser may suit
/// its lines far better.
///
/// With bits to spare, a band asks for ever finer steps, while one much
/// louder, at the finest at which its lines can be coded, stays behind. Were
/// only the steps asked for tried, one of the two would be left without
/// lines.
fn connect<'a>(tried: impl Iterator<Item = &'a mut Tried>) {
    let mut sent = 0usize;
    for tried in tried {
        let reached = sent.saturating_sub(usize::from(MAX_DIFFERENCE));
        if reached > tried.coarsest {
            continue;
        }
        if reached > tried.high {
            (tried.low, tried.high) = (reached, (reached + 2 * REACH).min(tried.coarsest));
        }
        sent = reached.max(tried.low);
    }
}

/// Of the steps that may be the last sent, from `first` on, those that may
/// be so on a way to the least, given what each costs above the best, and
/// the finest and the coarsest step tried for the bands to come.
///
/// A step that costs more than the longest codeword above the best is not,
/// where the best can be followed by every step that it can. The best
/// cannot where a step to come is more than [`MAX_DIFFERENCE`] away; the
/// steps nearer to that one are then needed, however dear.
fn needed(costs: &[f32], first: usize, (finest, coarsest): (usize, usize)) -> Range<usize> {
    let near = |cost: &f32| *cost <= LONGEST_DIFFERENCE;
    let from = costs.iter().position(near).unwrap_or(costs.len());
    let to = costs.iter().rposition(near).map_or(from, |i| i + 1);
    let reach = usize::from(MAX_DIFFERENCE);
    if first + costs.len() <= finest.saturating_add(reach) && coarsest <= first + reach {
        return from..to;
    }
    // Where no band with lines is best, any step can follow.
    let Some(best) = costs.iter().position(|&cost| cost == 0.0) else {
        return from..to;
    };
    let best = first + best;
    let finer = finest.saturating_add(reach) < best;
    let coarser = coarsest > best + reach;
    (if finer { 0 } else { from })..(if coarser { costs.len() } else { to })
}

/// The lesser of two costs, neither of them NaN, in one instruction.
fn least(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// The shifts (see [`Search`]) at which a channel's steps were chosen, and
/// the bits they were predicted to take.
struct Shifts {
    /// From the finest shift, each with its bits.
    tried: Vec<(f64, u32)>,
    /// Where none was tried yet, the first to try.
    first: f64,
    bits_per_step: f64,
    /// The bits that may be left (see [`SLACK_BITS`]).
    slack: u32,
    /// The shifts from which on no band's step is finer or coarser, or
    /// where the dearest hole costs [`DEAREST_HOLE`], if that is coarser.
    finest: f64,
    coarsest: f64,
}

impl Shifts {
    fn new(bands: &[Band], first: f64, bits_per_step: f64, slack: u32) -> Self {
        // A step beyond the steps tried.
        let reach = REACH as f64 + 1.0;
        let dearest = bands.iter().map(|band| band.hole).fold(0.0, f64::max);
        let finest = (bands.iter())
            .map(|band| f64::from(band.finest) - band.step)
            .fold(f64::INFINITY, f64::min)
            - reach;
        let finest = finest.max(8.0 / 3.0 * (dearest / DEAREST_HOLE).log2());
        // Every band without lines, however dear its hole.
        let coarsest = (bands.iter())
            .map(|band| f64::from(band.zero) - band.step)
            .chain((bands.iter()).map(|band| 8.0 / 3.0 * band.hole.max(1.0).log2()))
            .fold(f64::NEG_INFINITY, f64::max)
            + reach;
        Self {
            tried: Vec::new(),
            first: first.clamp(finest, coarsest),
            bits_per_step,
            slack,
            finest,
            coarsest,
        }
    }

    /// A shift at which `choose`, which gives the bits at a shift, gives no
    /// more than `wanted`, and fewer by `slack` at most or not
    /// [`RESOLUTION`] finer; or the coarsest, where it gives more there.
    /// The bits are taken to fall as the shift grows.
    fn fitting(&mut self, wanted: u32, mut choose: impl FnMut(f64) -> u32) -> f64 {
        let aim = f64::from(wanted.saturating_sub(self.slack / 2));
        loop {
            let i = self.tried.partition_point(|&(_, bits)| bits > wanted);
            let over = i.checked_sub(1).map(|i| self.tried[i]);
            let fits = self.tried.get(i).copied();
            let away = |bits: u32| (f64::from(bits) - aim).abs() / self.bits_per_step;
            let next = match (over, fits) {
                (None, None) => self.first,
                (Some((shift, _)), None) if shift >= self.coarsest => return shift,
                (Some((shift, bits)), None) => shift + away(bits).clamp(0.25, 16.0),
                (_, Some((shift, bits))) if wanted - bits <= self.slack => return shift,
                (None, Some((shift, _))) if shift <= self.finest => return shift,
                (None, Some((shift, bits))) => shift - away(bits).clamp(0.25, 16.0),
                (Some((over, _)), Some((fits, _))) if fits - over <= RESOLUTION => return fits,
                (Some((over, more)), Some((fits, fewer))) => {
                    let share = (f64::from(more) - aim) / f64::from(more - fewer);
                    over + (fits - over) * share.clamp(0.1, 0.9)
                }
            };
            let next = next.clamp(self.finest, self.coarsest);
            let bits = choose(next);
            let i = self.tried.partition_point(|&(shift, _)| shift < next);
            self.tried.insert(i, (next, bits));
        }
    }
}

/// The index in [`difference_lengths`] of a difference of 0.
const NO_DIFFERENCE: usize = 256;

/// The most bits a difference of scalefactors takes (Table A.1).
const LONGEST_DIFFERENCE: f32 = 19.0;

/// The bits of the codeword of each difference of two steps, the later less
/// the earlier, from [`NO_DIFFERENCE`]; infinite where none codes it.
fn difference_lengths() -> &'static [f32; 2 * NO_DIFFERENCE + TRIED] {
    static LENGTHS: OnceLock<[f32; 2 * NO_DIFFERENCE + TRIED]> = OnceLock::new();
    LENGTHS.get_or_init(|| {
        std::array::from_fn(|i| {
            scalefactors::difference_bits(i as i32 - NO_DIFFERENCE as i32)
                .map_or(f32::INFINITY, |bits| bits as f32)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::super::ChannelCoding;
    use super::super::inner::{Lines, decoder_gain, powers_four_thirds};
    use super::*;
    use crate::noiseless::spectrum;
    use crate::sampling_frequency::SamplingFrequency;
    use crate::window::{Grouping, WindowSequence, WindowShape, Windows};

    const FS: SamplingFrequency = SamplingFrequency::Hz44100;

    fn short() -> Windows {
        let starts = [true, false, false, true, false, true, true, false];
        Windows {
            sequence: WindowSequence::EightShort {
                grouping: Grouping::from_starts(starts),
            },
            shape: WindowShape::Sine,
        }
    }

    fn noise(seed: u64) -> [f64; FRAME_LINES] {
        let mut state = seed;
        std::array::from_fn(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let uniform = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            uniform * 1e5 / (1.0 + i as f64 / 50.0)
        })
    }

    fn counting(
        spectrum: &[f64; FRAME_LINES],
        windows: Windows,
        available_bits: u32,
    ) -> Counting<'_> {
        Counting::new(
            Lines::new(spectrum),
            ChannelCoding::single(windows, FS, available_bits),
        )
    }

    /// The allowed distortion of each band: its energy by `ratio`, given its
    /// group and number.
    fn xmin(
        spectrum: &[f64; FRAME_LINES],
        windows: Windows,
        ratio: impl Fn(usize, usize) -> f64,
    ) -> Vec<[f64; MAX_BANDS]> {
        (windows.groups_with_start(FS).enumerate())
            .map(|(g, (start, group))| {
                std::array::from_fn(|sfb| {
                    if sfb >= group.num_swb() {
                        return 0.0;
                    }
                    let lines = &spectrum[range(start, group, sfb)];
                    lines.iter().map(|x| x * x).sum::<f64>() * ratio(g, sfb)
                })
            })
            .collect()
    }

    /// The bits are fitted, and most of them used, however few or many, in
    /// long windows and short. Of such even noise, many bands can lose or
    /// gain their lines at once as the shift changes.
    #[test]
    fn the_steps_take_the_bits_available() {
        for windows in [Windows::LONG_SINE, short()] {
            for (seed, available) in (1..).zip((300..7000).step_by(170)) {
                let spectrum = noise(seed);
                let xmin = xmin(&spectrum, windows, |_, sfb| 0.5 / (1.0 + sfb as f64));
                let mut counting = counting(&spectrum, windows, available);
                let gain = choose_steps(&mut counting, &xmin).expect("bits enough");
                let bits = counting.into_channel(gain, MAX_BANDS).bits(false);
                assert!(bits <= available, "{available}: {bits}");
                assert!(5 * bits >= 4 * available, "{available}: {bits}");
            }
        }
    }

    /// The bits predicted at a shift are those of the lines and
    /// scalefactors chosen, and no other step tried for one band costs less,
    /// nor does leaving it without lines.
    #[test]
    fn the_steps_chosen_cost_the_least() {
        for (windows, shift) in [
            (Windows::LONG_SINE, 0.0),
            (Windows::LONG_SINE, 14.0),
            (Windows::LONG_SINE, 26.0),
            (short(), 10.0),
            (short(), 22.0),
        ] {
            let spectrum = noise(7);
            let xmin = xmin(&spectrum, windows, |g, sfb| {
                [0.01, 0.3, 0.002, 0.1][(g + sfb) % 4] * 1.1f64.powi(sfb as i32 % 7)
            });
            let counting = counting(&spectrum, windows, 100_000);
            let mut search = Search::new(&counting, &xmin);
            let predicted = search.choose(shift, &counting);
            let steps = search.steps.clone();
            assert!(steps.iter().flatten().count() > 10, "{shift}");
            // The cost and bits of any steps, worked out alone.
            let cost = |steps: &[Option<u8>]| {
                let (mut cost, mut bits, mut last) = (0.0, 0, None);
                for (band, step) in search.bands.iter().zip(steps) {
                    let Some(step) = *step else {
                        cost += band.hole;
                        continue;
                    };
                    let mut quantized = vec![0; band.lines.len()];
                    (counting.lines()).quantize(step, band.lines.clone(), &mut quantized);
                    let mut coded = CodedBand {
                        distortion: 0.0,
                        energy: 0.0,
                        bits: 0,
                    };
                    for (x, q) in spectrum[band.lines.clone()].iter().zip(&quantized) {
                        let line =
                            powers_four_thirds()[q.unsigned_abs() as usize] * decoder_gain(step);
                        coded.distortion += (x.abs() - line).powi(2);
                        coded.energy += line * line;
                    }
                    cost += band.cost(&coded);
                    bits += spectrum::least_bits(&quantized).unwrap();
                    let difference = i32::from(step) - i32::from(last.unwrap_or(step));
                    bits += scalefactors::difference_bits(difference)?;
                    last = Some(step);
                }
                Some((cost * (-3.0 / 8.0 * shift).exp2() + f64::from(bits), bits))
            };
            let (least, bits) = cost(&steps).unwrap();
            assert_eq!(bits, predicted, "{shift}");
            for k in 0..steps.len() {
                let Tried { low, high, .. } = search.stages[k].tried;
                let tried = (low..=high).map(|step| Some(step as u8));
                for step in tried.chain([None]) {
                    let mut steps = steps.clone();
                    steps[k] = step;
                    if let Some((other, _)) = cost(&steps) {
                        assert!(other > least - 1e-2, "{shift}, band {k}: {other} < {least}");
                    }
                }
            }
        }
    }

    /// A spectrum of lines in four bands alone, 4 or more bands apart: in
    /// each, `count` lines of about the level given.
    fn four_bands(levels: [f64; 4], count: usize) -> [f64; FRAME_LINES] {
        let group = Windows::LONG_SINE.groups(FS).next().unwrap();
        let mut spectrum = [0.0; FRAME_LINES];
        for (level, sfb) in levels.into_iter().zip([2, 6, 11, 20]) {
            for (i, x) in (spectrum[group.band(sfb)].iter_mut().take(count)).enumerate() {
                *x = level * (1.0 + 0.37 * i as f64) * [1.0, -0.6][i % 2];
            }
        }
        spectrum
    }

    /// Where the steps that bands ask for lie further apart than two
    /// scalefactors can differ, so that the best step of one leaves no way
    /// to the next, and leaving bands out costs up to 1e30 bits, the steps
    /// chosen still cost the least of all those tried: every choice of them
    /// is compared.
    #[test]
    fn bands_far_apart_in_level_cost_the_least() {
        let mut state = 5u64;
        let mut uniform = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..120 {
            let levels = std::array::from_fn(|_| 10f64.powf(uniform() * 11.0 - 5.0));
            let spectrum = four_bands(levels, [1, 2, 100][case % 3]);
            let ratio = 10f64.powf(-4.0 * uniform());
            let xmin = xmin(&spectrum, Windows::LONG_SINE, |_, _| ratio);
            let counting = counting(&spectrum, Windows::LONG_SINE, 100_000);
            let mut search = Search::new(&counting, &xmin);
            assert_eq!(search.bands.len(), 4);
            let Shifts {
                finest, coarsest, ..
            } = Shifts::new(&search.bands, 0.0, 1.0, 0);
            for share in [0.0, 0.1, 0.25, 0.5] {
                let shift = finest + share * (coarsest - finest);
                search.choose(shift, &counting);
                let scale = (-3.0 / 8.0 * shift).exp2();
                // What each band costs without lines, and at each step
                // tried.
                let choices: [Vec<(Option<u8>, f64)>; 4] = std::array::from_fn(|k| {
                    let Tried { low, high, .. } = search.stages[k].tried;
                    let coded = (low..=high).map(|step| {
                        let trial = search.trial(k, step, &counting);
                        let cost = trial.cost * scale + f64::from(trial.bits);
                        (Some(step as u8), cost)
                    });
                    let mut choices: Vec<_> = coded.collect();
                    choices.push((None, search.bands[k].hole * scale));
                    choices
                });
                let cost = |choice: [(Option<u8>, f64); 4]| {
                    let sent: Vec<i32> = (choice.iter())
                        .filter_map(|(step, _)| step.map(i32::from))
                        .collect();
                    let mut bits = scalefactors::difference_bits(0)? * sent.len().min(1) as u32;
                    for pair in sent.windows(2) {
                        bits += scalefactors::difference_bits(pair[1] - pair[0])?;
                    }
                    Some(choice.iter().map(|(_, own)| own).sum::<f64>() + f64::from(bits))
                };
                let mut least = f64::INFINITY;
                for &a in &choices[0] {
                    for &b in &choices[1] {
                        for &c in &choices[2] {
                            for &d in &choices[3] {
                                least = least.min(cost([a, b, c, d]).unwrap_or(f64::INFINITY));
                            }
                        }
                    }
                }
                let chosen = std::array::from_fn(|k| {
                    *(choices[k].iter())
                        .find(|(step, _)| *step == search.steps[k])
                        .expect("a step tried")
                });
                let chosen = cost(chosen).expect("differences with codewords");
                assert!(
                    chosen <= least * (1.0 + 1e-6) + 1e-2,
                    "{levels:?} at {shift}: {chosen} against {least}"
                );
            }
        }
    }

    /// Given bits to spare, every band is coded with lines, however far
    /// apart their levels, where scalefactors can differ by as much.
    #[test]
    fn no_band_is_left_out_with_bits_to_spare() {
        for levels in [
            [1e5, 1e1, 1e1, 1e1],
            [1e0, 1e5, 1e1, 1e-1],
            [1e-1, 1e2, 1e5, 1e-1],
            [1e5, 1e-2, 1e2, 1e5],
            [1e5, 1e4, 1e5, 3e-1],
        ] {
            let spectrum = four_bands(levels, 100);
            let xmin = xmin(&spectrum, Windows::LONG_SINE, |_, _| 1e-2);
            for available in [2000, 4000, 6000] {
                let mut counting = counting(&spectrum, Windows::LONG_SINE, available);
                let gain = choose_steps(&mut counting, &xmin).expect("bits enough");
                let channel = counting.into_channel(gain, MAX_BANDS);
                let group = Windows::LONG_SINE.groups(FS).next().unwrap();
                for sfb in [2, 6, 11, 20] {
                    let coded = channel.lines()[group.band(sfb)].iter().any(|&q| q != 0);
                    assert!(coded, "{levels:?} in {available} bits: band {sfb}");
                }
            }
        }
    }

    /// The noise follows the allowance: of two halves of the spectrum, the
    /// one allowed less is quantized finer than where both are allowed alike.
    #[test]
    fn a_band_allowed_less_noise_is_quantized_finer() {
        let spectrum = noise(4);
        let windows = Windows::LONG_SINE;
        let mean_step = |low: f64| {
            let xmin = xmin(
                &spectrum,
                windows,
                |_, sfb| if sfb < 20 { low } else { 1e-1 },
            );
            let mut counting = counting(&spectrum, windows, 3000);
            let gain = choose_steps(&mut counting, &xmin).unwrap();
            let channel = counting.into_channel(gain, MAX_BANDS);
            let (group, _) = channel.groups().next().unwrap();
            let steps = group.scalefactors[..20].iter().copied().map(f64::from);
            steps.sum::<f64>() / 20.0
        };
        let (strict, alike) = (mean_step(1e-4), mean_step(1e-1));
        assert!(strict < alike - 4.0, "{strict} against {alike}");
    }

    /// A quiet band from 15 to 19 kHz that the threshold in quiet masks is
    /// coded with lines given bits to spare, though not given few, and one
    /// as masked below 15 kHz is not (see [`TREBLE`]).
    #[test]
    fn masked_treble_is_coded_with_bits_to_spare() {
        let windows = Windows::LONG_SINE;
        let group = windows.groups(FS).next().unwrap();
        let treble = first_band_above(FS, group.transform(), TREBLE.start)
            ..first_band_above(FS, group.transform(), TREBLE.end);
        let quiet = treble.start - 4..treble.end;
        let mut spectrum = noise(9);
        for sfb in quiet.clone() {
            for x in &mut spectrum[group.band(sfb)] {
                *x = 2.0 * x.signum();
            }
        }
        // 40 dB above the quiet bands' energy.
        let xmin = xmin(&spectrum, windows, |_, sfb| {
            if quiet.contains(&sfb) { 1e4 } else { 1e2 }
        });
        let coded = |available| {
            let mut counting = counting(&spectrum, windows, available);
            let gain = choose_steps(&mut counting, &xmin).unwrap();
            let channel = counting.into_channel(gain, MAX_BANDS);
            let lines = channel.lines();
            let coded = |sfb: &usize| lines[group.band(*sfb)].iter().any(|&q| q != 0);
            (
                treble.clone().filter(coded).count(),
                (quiet.start..treble.start).filter(coded).count(),
            )
        };
        assert_eq!(coded(3000), (0, 0));
        assert_eq!(coded(4000), (treble.len(), 0));
        assert_eq!(coded(5000), (treble.len(), 0));
    }

    /// Lines that no step codes, and bits too few for any line, choose no
    /// steps or none with lines.
    #[test]
    fn no_lines_are_coded_where_none_can_be() {
        let windows = Windows::LONG_SINE;
        let silent = [0.0; FRAME_LINES];
        let allowed = [[1.0; MAX_BANDS]];
        assert!(choose_steps(&mut counting(&silent, windows, 1000), &allowed).is_none());
        let loud = noise(5).map(|x| x * 1e3);
        let least = crate::channel::CodedChannel::silent(windows, FS).bits(false);
        let mut counting = counting(&loud, windows, least);
        let gain = choose_steps(&mut counting, &allowed).expect("every band without lines");
        assert_eq!(counting.into_channel(gain, MAX_BANDS).bits(false), least);
    }
}

// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The envelopes and noise floors of a frame: the energies of the
//! envelopes, estimated from the QMF subband samples (ISO/IEC 14496-3,
//! 4.B.18.4); their quantization, and that of the noise floors (4.B.18.6);
//! and the delta coding of both in time or frequency (4.B.18.7), from the
//! values a decoder holds from the frame before.

use super::bitstream::{Grid, RATE, huffman_len};
use super::frequency::BandTables;
use super::qmf::Complex;
use super::tables::{
    F_ENV_1_5DB, F_ENV_3_0DB, F_ENV_BAL_1_5DB, F_ENV_BAL_3_0DB, F_NOISE_3_0DB, F_NOISE_BAL_3_0DB,
    HuffmanTable, T_ENV_1_5DB, T_ENV_3_0DB, T_ENV_BAL_1_5DB, T_ENV_BAL_3_0DB, T_NOISE_3_0DB,
    T_NOISE_BAL_3_0DB,
};

/// `NOISE_FLOOR_OFFSET` (4.6.18.2.5).
pub const NOISE_FLOOR_OFFSET: f64 = 6.0;

/// The largest quantized noise floor (4.6.18.3.6).
pub const MAX_NOISE: i32 = 30;

/// `panOffset` of the envelopes, by `bs_amp_res`, and of the noise
/// floors (4.6.18.2.6).
pub fn pan_offset(amp_res: bool) -> i32 {
    if amp_res { 12 } else { 24 }
}
const NOISE_PAN_OFFSET: i32 = 12;

/// `a`: the quantization steps of an envelope in a factor of 2 of energy,
/// by `bs_amp_res` (4.B.18.6).
fn steps(amp_res: bool) -> f64 {
    if amp_res { 1.0 } else { 2.0 }
}

/// The energies of each band of each envelope of a channel's frame from
/// its subband samples `x`, `x[i][k]` the sample of subband `k` at the
/// frame's subband sample `i`, as 4.B.18.4 has them: the mean of their
/// squared magnitudes over the envelope's time slots and the band's
/// subbands.
pub fn energies(x: &[[Complex; 64]], grid: &Grid, bands: &BandTables) -> Vec<Vec<f64>> {
    band_sums(grid, bands, |i, k| x[i][k].norm_sqr())
}

/// The energies of each band of each envelope of a coupled pair, from each
/// channel's at the decoder's scale (4.B.18.4): the mean, and the ratio of
/// the left's to the right's.
pub fn couple(l: &[Vec<f64>], r: &[Vec<f64>]) -> [Vec<Vec<f64>>; 2] {
    let mean = (l.iter().zip(r))
        .map(|(l, r)| l.iter().zip(r).map(|(l, r)| (l + r) / 2.0).collect())
        .collect();
    // Spec gap: 4.B.18.4 adds an epsilon to both sums of the ratio, so
    // that the right's may be zero, and leaves its value open. It is
    // added here to the means, whose ratio is that of the sums: TINY, far
    // below what quantizes above zero, so that silence in both gives a
    // ratio of 1.
    let ratio = (l.iter().zip(r))
        .map(|(l, r)| {
            (l.iter().zip(r))
                .map(|(l, r)| (l + TINY) / (r + TINY))
                .collect()
        })
        .collect();
    [mean, ratio]
}

/// Whether the balance of a coupled pair reaches the ratio of its channels'
/// energies in each band of each envelope, given as [`couple`] takes them:
/// up to `2^12`, whatever its steps (see [`quantize_balance`]). Beyond it, the
/// quieter channel would get the louder's band 36 dB down, above its own.
/// Energies below 64, the least that either channel is sent alone, count as
/// that.
pub fn balance_reaches(l: &[Vec<f64>], r: &[Vec<f64>]) -> bool {
    let most = f64::from(pan_offset(true)).exp2();
    (l.iter().flatten().zip(r.iter().flatten())).all(|(&l, &r)| {
        let (l, r) = (l.max(64.0), r.max(64.0));
        l <= most * r && r <= most * l
    })
}

/// An energy far below 64, at the decoder's scale, the least an envelope
/// quantizes above zero.
const TINY: f64 = 1e-6;

/// For each envelope of `grid` and each of its bands, the mean of `value`
/// at each subband sample and subband of the band, `value(i, k)` that at
/// the frame's subband sample `i` and subband `k`.
fn band_sums(
    grid: &Grid,
    bands: &BandTables,
    value: impl Fn(usize, usize) -> f64,
) -> Vec<Vec<f64>> {
    let borders = grid.borders();
    (0..grid.envelopes())
        .map(|l| {
            let (from, to) = (RATE * borders[l], RATE * borders[l + 1]);
            let table = bands.envelope(grid.freq_res(l));
            table
                .windows(2)
                .map(|band| {
                    let (kl, kh) = (band[0], band[1]);
                    let sum: f64 = (from..to)
                        .map(|i| (kl..kh).map(|k| value(i, k)).sum::<f64>())
                        .sum();
                    sum / ((to - from) * (kh - kl)) as f64
                })
                .collect()
        })
        .collect()
}

/// `INT()`: the integer part (clause 1.5 of ISO/IEC 14496-3).
fn int(x: f64) -> i32 {
    x.trunc() as i32
}

/// `E_Q` of an energy of a single channel or of a pair's channel without
/// coupling (4.B.18.6): `INT(a * max(log2(E / 64), 0) + 0.5)`, at most
/// [`MOST_EXPONENT`] times `a`.
pub fn quantize_level(energy: f64, amp_res: bool) -> i32 {
    quantize_up_to(energy, amp_res, MOST_EXPONENT)
}

/// `E_Q` of a coupled pair's mean energy, as [`quantize_level`] gives it,
/// but at most [`MOST_EXPONENT`] less 1 times `a`: the dequantization of
/// a coupled pair raises it by a factor of 2 (4.6.18.3.5).
pub fn quantize_mean(energy: f64, amp_res: bool) -> i32 {
    quantize_up_to(energy, amp_res, MOST_EXPONENT - 1)
}

fn quantize_up_to(energy: f64, amp_res: bool, exponent: i32) -> i32 {
    let a = steps(amp_res);
    int(a * (energy / 64.0).log2().max(0.0) + 0.5).min(exponent * a as i32)
}

/// The largest exponent `x` of the energies `64 * 2^x` that the
/// envelopes sent dequantize to (4.6.18.3.5): `E / a` of a channel coded
/// alone, and `E_0 / a + 1` of a coupled pair, before its balance divides
/// it.
///
/// Spec gap: the standard bounds an envelope's values only by the bits of
/// its start value, 7 at steps of 1.5 dB and 6 at 3.0 dB, and the range of
/// the Huffman tables of its deltas (4.6.18.3.6), which allow exponents up
/// to 63.5. An exponent of 60 is some 90 dB above what full-scale white
/// noise gives a band, which only samples tens of thousands of times full
/// scale reach; an energy above it is sent at it.
///
/// Settled by decoding with ffmpeg and FAAD2 (black box): ffmpeg reports
/// an overflow in dequantizing envelopes whose exponent is 60.5 or 61, of
/// a channel coded alone or of a coupled pair, and none at 60; FAAD2
/// reports none. The conformance test is
/// `ffmpeg_and_faad_decode_envelopes_of_the_loudest_input`.
pub const MOST_EXPONENT: i32 = 60;

/// `E_Q` of the second channel of a coupled pair, of a ratio of energies
/// (4.B.18.6), an even number within `[0, 2 * panOffset]`.
///
/// Spec gap: 4.B.18.6 gives `INT(a * log2(E) + 0.5) + panOffset`, and asks
/// that the value "be quantised to multiples of two", without saying how.
/// It is the even value nearest to `a * log2(E) + panOffset`, within the
/// range that the balance's start value and the decoder's dequantization
/// (4.6.18.3.5) span.
pub fn quantize_balance(ratio: f64, amp_res: bool) -> i32 {
    let pan = pan_offset(amp_res);
    let limit = f64::from(pan / 2);
    let half = (steps(amp_res) * ratio.log2() / 2.0)
        .round()
        .clamp(-limit, limit) as i32;
    pan + 2 * half
}

/// `Q_Q` of a noise floor scalefactor (4.B.18.6):
/// `INT(NOISE_FLOOR_OFFSET - log2(Q) + 0.5)`, within `[0, 30]`.
pub fn quantize_noise(q: f64) -> i32 {
    let x = NOISE_FLOOR_OFFSET - q.log2() + 0.5;
    // A noise floor of zero, or beyond 2^-24, is the least.
    if x.is_nan() || x >= f64::from(MAX_NOISE) {
        MAX_NOISE
    } else {
        int(x).clamp(0, MAX_NOISE)
    }
}

/// `Q_Q` of the second channel of a coupled pair, of the ratio of the
/// channels' noise floors (4.B.18.6), an even number within `[0, 24]`.
///
/// Spec gap: as for the envelopes (see [`quantize_balance`]), the value
/// is the even value nearest to `log2(Q_left / Q_right) + panOffset(1)`.
pub fn quantize_noise_balance(left: f64, right: f64) -> i32 {
    let half = ((left / right).log2() / 2.0).round();
    let half = if half.is_nan() {
        0
    } else {
        half.clamp(-6.0, 6.0) as i32
    };
    NOISE_PAN_OFFSET + 2 * half
}

/// `Q` of a coupled pair's first channel, from the channels' noise floors
/// (4.B.18.6): that of their mean.
pub fn quantize_noise_level(left: f64, right: f64) -> i32 {
    quantize_noise((left + right) / 2.0)
}

/// The noise floor scalefactor a decoder takes from a quantized `Q_Q`:
/// `2^(NOISE_FLOOR_OFFSET - Q)` (4.6.18.3.5).
#[cfg(test)]
pub fn dequantize_noise(q: i32) -> f64 {
    (NOISE_FLOOR_OFFSET - f64::from(q)).exp2()
}

/// The envelope energy a decoder takes from a quantized `E_Q`:
/// `64 * 2^(E / a)` (4.6.18.3.5).
#[cfg(test)]
pub fn dequantize_level(e: i32, amp_res: bool) -> f64 {
    64.0 * (f64::from(e) / steps(amp_res)).exp2()
}

/// How the values of a channel are delta coded: in its Huffman tables,
/// with `delta` the step of its values (2 for the second channel of a
/// coupled pair, `δ` of 4.6.18.3.4), the start value's bits, and the
/// largest start value.
#[derive(Clone, Copy, Debug)]
pub struct DeltaCoding {
    pub time: HuffmanTable,
    pub frequency: HuffmanTable,
    pub delta: i32,
    pub start_bits: u32,
}

impl DeltaCoding {
    /// The coding of envelopes: of the balance where `balance`, in steps of
    /// 3.0 dB where `amp_res` (Table 4.77).
    pub fn envelope(balance: bool, amp_res: bool) -> Self {
        let (time, frequency, start_bits) = match (balance, amp_res) {
            (true, true) => (T_ENV_BAL_3_0DB, F_ENV_BAL_3_0DB, 5),
            (true, false) => (T_ENV_BAL_1_5DB, F_ENV_BAL_1_5DB, 6),
            (false, true) => (T_ENV_3_0DB, F_ENV_3_0DB, 6),
            (false, false) => (T_ENV_1_5DB, F_ENV_1_5DB, 7),
        };
        Self {
            time,
            frequency,
            delta: if balance { 2 } else { 1 },
            start_bits,
        }
    }

    /// The coding of noise floors: of the balance where `balance` (Table
    /// 4.78).
    pub fn noise(balance: bool) -> Self {
        let (time, frequency) = if balance {
            (T_NOISE_BAL_3_0DB, F_NOISE_BAL_3_0DB)
        } else {
            (T_NOISE_3_0DB, F_NOISE_3_0DB)
        };
        Self {
            time,
            frequency,
            delta: if balance { 2 } else { 1 },
            start_bits: 5,
        }
    }

    /// The values sent for `values`, coded in frequency (4.B.18.7): the
    /// start value, then each value's difference from the one before, each
    /// divided by `delta`; and their bits. A difference beyond the table's
    /// largest is sent as the largest, and `values` changed to what a
    /// decoder makes of them.
    pub fn frequency(&self, values: &mut [i32]) -> (Vec<i32>, u32) {
        let max_start = (1 << self.start_bits) - 1;
        let start = (values[0] / self.delta).clamp(0, max_start);
        values[0] = start * self.delta;
        let mut sent = vec![start];
        let mut bits = self.start_bits;
        for k in 1..values.len() {
            let lav = self.frequency.lav;
            let d = ((values[k] - values[k - 1]) / self.delta).clamp(-lav, lav);
            values[k] = values[k - 1] + d * self.delta;
            bits += huffman_len(&self.frequency, d).expect("within the table");
            sent.push(d);
        }
        (sent, bits)
    }

    /// The values sent for `values`, coded in time from `reference`
    /// (4.B.18.7): each value's difference from the reference, divided by
    /// `delta`; and their bits. `None` if a difference is beyond the
    /// table's largest.
    ///
    /// Spec reading: 4.B.18.7 prints the difference in time as the
    /// reference less the value, `δ · (g_E(k, l) - E_Q(k, l))`, which is
    /// the decoder's of 4.6.18.3.4 negated: it adds the difference to the
    /// reference, `E(k, l) = g_E(k, l) + δ · E_Delta(k, l)`. The value less
    /// the reference is sent, as the decoder reads it, and as 4.B.18.7
    /// itself has it in frequency, `δ · (E_Q(k, l) - E_Q(k - 1, l))`.
    pub fn time(&self, values: &[i32], reference: &[i32]) -> Option<(Vec<i32>, u32)> {
        let mut bits = 0;
        let sent = (values.iter().zip(reference))
            .map(|(&v, &r)| {
                let d = (v - r) / self.delta;
                bits += huffman_len(&self.time, d)?;
                Some(d)
            })
            .collect::<Option<Vec<i32>>>()?;
        Some((sent, bits))
    }
}

/// The values of the envelope before `l` that an envelope of resolution
/// `high` is coded in time from: `g_E(i(k), l)` of each of its bands
/// (4.6.18.3.4), `previous` being of resolution `previous_high`.
pub fn time_reference(
    previous: &[i32],
    previous_high: bool,
    high: bool,
    bands: &BandTables,
) -> Vec<i32> {
    if previous_high == high {
        return previous.to_vec();
    }
    let (table, previous_table) = (bands.envelope(high), bands.envelope(previous_high));
    (0..table.len() - 1)
        .map(|k| {
            let i = if high {
                // fTableLow(i) <= fTableHigh(k) < fTableLow(i + 1)
                previous_table
                    .windows(2)
                    .position(|w| w[0] <= table[k] && table[k] < w[1])
                    .expect("a low band holds each high band")
            } else {
                // fTableHigh(i) = fTableLow(k)
                (previous_table.iter())
                    .position(|&b| b == table[k])
                    .expect("each low border is a high border")
            };
            previous[i]
        })
        .collect()
}

/// A channel's envelopes or noise floors coded, each in the cheaper
/// direction allowed: `(directions, sent values, bits)`, the directions
/// set where coded in time. `values` are changed to what a decoder makes
/// of them. The first is coded in time only where `previous` is given:
/// the last values of the frame before, as a decoder holds them, by the
/// first's reference (see [`time_reference`]); each after it from the one
/// before, by `reference`.
pub fn code(
    coding: &DeltaCoding,
    values: &mut [Vec<i32>],
    previous: Option<Vec<i32>>,
    reference: impl Fn(&[i32], usize) -> Vec<i32>,
) -> (Vec<bool>, Vec<Vec<i32>>, u32) {
    let mut directions = Vec::with_capacity(values.len());
    let mut sent = Vec::with_capacity(values.len());
    let mut bits = 0;
    for l in 0..values.len() {
        let reference = if l == 0 {
            previous.clone()
        } else {
            Some(reference(&values[l - 1], l))
        };
        let time = (reference.as_ref()).and_then(|r| coding.time(&values[l], r));
        let mut in_frequency = values[l].clone();
        let (f_sent, f_bits) = coding.frequency(&mut in_frequency);
        match time {
            Some((t_sent, t_bits)) if t_bits < f_bits => {
                directions.push(true);
                sent.push(t_sent);
                bits += t_bits;
            }
            _ => {
                directions.push(false);
                sent.push(f_sent);
                bits += f_bits;
                values[l] = in_frequency;
            }
        }
    }
    (directions, sent, bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbr::frequency::BandParameters;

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

    #[test]
    fn levels_quantize_in_steps_of_the_resolution() {
        // 64 * 2^(10 / 2), at 1.5 dB.
        assert_eq!(quantize_level(64.0 * 32.0, false), 10);
        assert_eq!(quantize_level(64.0 * 32.0, true), 5);
        assert_eq!(quantize_level(1.0, false), 0);
        for e in 0..100 {
            let energy = dequantize_level(e, false);
            assert_eq!(quantize_level(energy * 1.01, false), e);
        }
        // At most an exponent of 60, and of 59 for a coupled pair's mean,
        // which the decoder doubles.
        let loud = 64.0 * 2f64.powi(70);
        assert_eq!(quantize_level(loud, false), 120);
        assert_eq!(quantize_level(loud, true), 60);
        assert_eq!(quantize_mean(loud, false), 118);
        assert_eq!(quantize_mean(loud, true), 59);
        assert_eq!(quantize_mean(64.0 * 32.0, false), 10);
    }

    #[test]
    fn balances_are_even_and_centred() {
        assert_eq!(quantize_balance(1.0, false), 24);
        assert_eq!(quantize_balance(4.0, false), 28);
        assert_eq!(quantize_balance(1e-30, false), 0);
        assert_eq!(quantize_balance(1e30, true), 24);
        // Ratios of a silent channel: limits that the doubling must not
        // overflow.
        for (amp_res, most) in [(false, 48), (true, 24)] {
            assert_eq!(quantize_balance(0.0, amp_res), 0);
            assert_eq!(quantize_balance(f64::INFINITY, amp_res), most);
        }
        assert_eq!(quantize_noise_balance(1.0, 1.0), 12);
        assert_eq!(quantize_noise_balance(1.0, 0.0), 24);
    }

    #[test]
    fn noise_floors_quantize_within_their_range() {
        assert_eq!(quantize_noise(1.0), 6);
        assert_eq!(quantize_noise(0.0), 30);
        assert_eq!(quantize_noise(1000.0), 0);
        assert_eq!(dequantize_noise(6), 1.0);
    }

    #[test]
    fn values_decode_from_what_is_sent() {
        let coding = DeltaCoding::envelope(false, false);
        let mut values = vec![vec![40, 42, 41, 30, 30]];
        let (directions, sent, _) = code(&coding, &mut values, None, |_, _| unreachable!());
        assert_eq!(directions, [false]);
        let decoded: Vec<i32> = (sent[0].iter())
            .scan(0, |acc, d| {
                *acc += d;
                Some(*acc)
            })
            .collect();
        assert_eq!(decoded, values[0]);
        // The same again is cheaper in time.
        let mut again = values.clone();
        let (directions, sent, _) = code(
            &coding,
            &mut again,
            Some(values[0].clone()),
            |_, _| unreachable!(),
        );
        assert_eq!(directions, [true]);
        assert_eq!(sent[0], [0; 5]);
    }

    #[test]
    fn balances_are_sent_halved() {
        let coding = DeltaCoding::envelope(true, false);
        let mut values = vec![vec![24, 28, 20]];
        let (_, sent, _) = code(&coding, &mut values, None, |_, _| unreachable!());
        assert_eq!(sent[0], [12, 2, -4]);
    }

    #[test]
    fn references_map_between_resolutions() {
        let t = tables();
        let high: Vec<i32> = (0..t.n_high() as i32).collect();
        let low = time_reference(&high, true, false, &t);
        assert_eq!(low.len(), t.n_low());
        for (k, &v) in low.iter().enumerate() {
            assert_eq!(t.high[v as usize], t.low[k]);
        }
        let back = time_reference(&low, false, true, &t);
        assert_eq!(back.len(), t.n_high());
        for (k, &v) in back.iter().enumerate() {
            let i = low.iter().position(|&x| x == v).unwrap();
            assert!(t.low[i] <= t.high[k] && t.high[k] < t.low[i + 1]);
        }
    }

    #[test]
    fn a_flat_envelope_has_the_energy_of_each_subband() {
        let t = tables();
        let mut x = vec![[Complex::default(); 64]; 32];
        for row in &mut x {
            for (k, s) in row.iter_mut().enumerate() {
                s.re = k as f64;
            }
        }
        let grid = Grid::FixFix {
            envelopes: 2,
            freq_res: true,
        };
        let e = energies(&x, &grid, &t);
        assert_eq!(e.len(), 2);
        let (kl, kh) = (t.high[0], t.high[1]);
        let expected = (kl..kh).map(|k| (k * k) as f64).sum::<f64>() / (kh - kl) as f64;
        assert!((e[1][0] - expected).abs() < 1e-9);
    }
}

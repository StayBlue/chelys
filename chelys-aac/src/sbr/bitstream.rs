// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The SBR payload of an AAC element (ISO/IEC 14496-3, 4.4.2.8): the
//! `sbr_extension_data()` that a fill element carries after the element
//! (4.5.2.8.2.2), with its `sbr_header()` and the `sbr_data()` of a single
//! channel element or a channel pair element, as the encoder writes them.

use chelys_core::__private::bitstream::BitWriter;

use super::frequency::{BandParameters, BandTables};
use super::tables::{
    F_ENV_1_5DB, F_ENV_3_0DB, F_ENV_BAL_1_5DB, F_ENV_BAL_3_0DB, F_NOISE_3_0DB, F_NOISE_BAL_3_0DB,
    HuffmanTable, T_ENV_1_5DB, T_ENV_3_0DB, T_ENV_BAL_1_5DB, T_ENV_BAL_3_0DB, T_NOISE_3_0DB,
    T_NOISE_BAL_3_0DB,
};
use crate::ps::bitstream::{EXTENSION_ID_PS, PsData};

/// `numTimeSlots` of a frame of 1024 samples (4.6.18.2.6).
pub const TIME_SLOTS: usize = 16;

/// `RATE`, the QMF subband samples of a time slot (4.6.18.2.5).
pub const RATE: usize = 2;

/// `ptr_bits` of `bs_pointer` for `le` envelopes (Table 4.74):
/// `ceil(log2(LE + 1))`.
fn ptr_bits(le: usize) -> u32 {
    usize::BITS - le.leading_zeros()
}

/// The fields of an `sbr_header()` (Table 4.68).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// `bs_amp_res`: envelopes in steps of 3.0 dB where set, of 1.5 dB
    /// where not (Table 4.110).
    pub amp_res: bool,
    pub bands: BandParameters,
    pub limiter_bands: u8,
    pub limiter_gains: u8,
    pub interpol_freq: bool,
    pub smoothing_mode: bool,
}

impl Header {
    /// The defaults of the fields of `bs_header_extra_2` (Tables 4.114 to
    /// 4.117).
    pub const DEFAULT_LIMITER_BANDS: u8 = 2;
    pub const DEFAULT_LIMITER_GAINS: u8 = 2;
    pub const DEFAULT_INTERPOL_FREQ: bool = true;
    pub const DEFAULT_SMOOTHING_MODE: bool = true;

    /// A header of `bands`, with envelopes in steps of `amp_res` and the
    /// defaults of `bs_header_extra_2`.
    pub fn new(bands: BandParameters, amp_res: bool) -> Self {
        Self {
            amp_res,
            bands,
            limiter_bands: Self::DEFAULT_LIMITER_BANDS,
            limiter_gains: Self::DEFAULT_LIMITER_GAINS,
            interpol_freq: Self::DEFAULT_INTERPOL_FREQ,
            smoothing_mode: Self::DEFAULT_SMOOTHING_MODE,
        }
    }

    /// Whether each field fits the bits `sbr_header()` gives it (Table
    /// 4.68), those of the frequency band tables among them (see
    /// [`BandParameters::fit_their_fields`]): `bs_limiter_bands` and
    /// `bs_limiter_gains` 2.
    pub fn fits_its_fields(&self) -> bool {
        self.bands.fit_their_fields() && self.limiter_bands < 4 && self.limiter_gains < 4
    }

    /// Whether the fields of `bs_header_extra_1` differ from their
    /// defaults, so that it is sent.
    fn extra_1(&self) -> bool {
        let b = &self.bands;
        b.freq_scale != BandParameters::DEFAULT_FREQ_SCALE
            || b.alter_scale != BandParameters::DEFAULT_ALTER_SCALE
            || b.noise_bands != BandParameters::DEFAULT_NOISE_BANDS
    }

    /// Whether the fields of `bs_header_extra_2` differ from their
    /// defaults, so that it is sent.
    fn extra_2(&self) -> bool {
        self.limiter_bands != Self::DEFAULT_LIMITER_BANDS
            || self.limiter_gains != Self::DEFAULT_LIMITER_GAINS
            || self.interpol_freq != Self::DEFAULT_INTERPOL_FREQ
            || self.smoothing_mode != Self::DEFAULT_SMOOTHING_MODE
    }

    /// Writes `sbr_header()`.
    ///
    /// # Panics
    ///
    /// If a field does not [fit its bits](Self::fits_its_fields): a
    /// caller's error.
    pub fn write(&self, w: &mut BitWriter) {
        assert!(self.fits_its_fields(), "a header field beyond its bits");
        let b = &self.bands;
        w.write_bool(self.amp_res);
        w.write(u32::from(b.start_freq), 4);
        w.write(u32::from(b.stop_freq), 4);
        w.write(u32::from(b.xover_band), 3);
        w.write(0, 2); // bs_reserved
        let (extra_1, extra_2) = (self.extra_1(), self.extra_2());
        w.write_bool(extra_1);
        w.write_bool(extra_2);
        if extra_1 {
            w.write(u32::from(b.freq_scale), 2);
            w.write_bool(b.alter_scale);
            w.write(u32::from(b.noise_bands), 2);
        }
        if extra_2 {
            w.write(u32::from(self.limiter_bands), 2);
            w.write(u32::from(self.limiter_gains), 2);
            w.write_bool(self.interpol_freq);
            w.write_bool(self.smoothing_mode);
        }
    }
}

/// The time/frequency grid of a channel's frame (Table 4.74,
/// 4.6.18.3.3): its class, the borders of its envelopes, and each
/// envelope's frequency resolution, high where set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Grid {
    /// `FIXFIX`: 1, 2 or 4 envelopes of equal length, of one resolution.
    FixFix { envelopes: usize, freq_res: bool },
    /// `FIXVAR`: from the frame's start to `bs_var_bord_1` past its end,
    /// the borders before that given by `rel` (`bs_rel_bord_1`), each the
    /// time slots from the border after it, the last first.
    FixVar {
        var_bord: u8,
        rel: Vec<u8>,
        pointer: u8,
        freq_res: Vec<bool>,
    },
    /// `VARFIX`: from `bs_var_bord_0` to the frame's end, the borders
    /// after it given by `rel` (`bs_rel_bord_0`), each the time slots from
    /// the border before it.
    VarFix {
        var_bord: u8,
        rel: Vec<u8>,
        pointer: u8,
        freq_res: Vec<bool>,
    },
    /// `VARVAR`: from `bs_var_bord_0` to `bs_var_bord_1` past the frame's
    /// end, with borders from each.
    VarVar {
        var_bord_0: u8,
        var_bord_1: u8,
        rel_0: Vec<u8>,
        rel_1: Vec<u8>,
        pointer: u8,
        freq_res: Vec<bool>,
    },
}

impl Grid {
    /// `LE`, `bs_num_env`.
    pub fn envelopes(&self) -> usize {
        match self {
            Self::FixFix { envelopes, .. } => *envelopes,
            Self::FixVar { rel, .. } | Self::VarFix { rel, .. } => rel.len() + 1,
            Self::VarVar { rel_0, rel_1, .. } => rel_0.len() + rel_1.len() + 1,
        }
    }

    /// `LQ`, `bs_num_noise`.
    pub fn noise_floors(&self) -> usize {
        if self.envelopes() > 1 { 2 } else { 1 }
    }

    /// `r(l)`: whether envelope `l` is of high frequency resolution.
    pub fn freq_res(&self, l: usize) -> bool {
        match self {
            Self::FixFix { freq_res, .. } => *freq_res,
            Self::FixVar { freq_res, .. }
            | Self::VarFix { freq_res, .. }
            | Self::VarVar { freq_res, .. } => freq_res[l],
        }
    }

    /// Whether the grid sets `bs_amp_res` to 0 (Table 4.74): a `FIXFIX`
    /// frame of one envelope.
    pub fn forces_fine_steps(&self) -> bool {
        matches!(self, Self::FixFix { envelopes: 1, .. })
    }

    /// Whether the grid can be written as it is and gives envelopes and
    /// noise floors of at least one time slot each: its fields within
    /// their bits (Table 4.74); `bs_num_env` within 4.6.18.3.6's limit;
    /// the relative borders those that `bs_rel_bord` codes, 2, 4, 6 or 8;
    /// a frequency resolution for each envelope; each border of `tE` after
    /// the one before it; and, where there are two noise floors, the
    /// middle border of Table 4.193 between the first and the last
    /// borders.
    pub fn is_valid(&self) -> bool {
        let rel_fits = |rel: &[u8]| rel.len() < 4 && rel.iter().all(|r| matches!(r, 2 | 4 | 6 | 8));
        let le = self.envelopes();
        let fields = match self {
            Self::FixFix { envelopes, .. } => matches!(envelopes, 1 | 2 | 4),
            Self::FixVar {
                var_bord,
                rel,
                pointer,
                freq_res,
            }
            | Self::VarFix {
                var_bord,
                rel,
                pointer,
                freq_res,
            } => {
                *var_bord < 4
                    && rel_fits(rel)
                    && u32::from(*pointer) < 1 << ptr_bits(le)
                    && freq_res.len() == le
            }
            Self::VarVar {
                var_bord_0,
                var_bord_1,
                rel_0,
                rel_1,
                pointer,
                freq_res,
            } => {
                *var_bord_0 < 4
                    && *var_bord_1 < 4
                    && rel_fits(rel_0)
                    && rel_fits(rel_1)
                    && le <= 5
                    && u32::from(*pointer) < 1 << ptr_bits(le)
                    && freq_res.len() == le
            }
        };
        if !fields {
            return false;
        }
        let Some(t) = self.signed_borders() else {
            return false;
        };
        if t[0] < 0 || t.windows(2).any(|w| w[0] >= w[1]) {
            return false;
        }
        le == 1 || (1..le as i64).contains(&self.middle_border())
    }

    /// `tE` in signed time slots, which [`Self::is_valid`] checks: none
    /// where a sum overflows.
    fn signed_borders(&self) -> Option<Vec<i64>> {
        let n = TIME_SLOTS as i64;
        let le = self.envelopes();
        let sum = |rel: &[u8]| rel.iter().map(|&r| i64::from(r)).sum::<i64>();
        let (lead, trail, rel_lead, rel_trail): (i64, i64, Vec<u8>, Vec<u8>) = match self {
            Self::FixFix { envelopes, .. } => {
                let step = (n as f64 / *envelopes as f64).round() as u8;
                (0, n, vec![step; envelopes - 1], Vec::new())
            }
            Self::FixVar { var_bord, rel, .. } => {
                (0, i64::from(*var_bord) + n, Vec::new(), rel.clone())
            }
            Self::VarFix { var_bord, rel, .. } => {
                (i64::from(*var_bord), n, rel.clone(), Vec::new())
            }
            Self::VarVar {
                var_bord_0,
                var_bord_1,
                rel_0,
                rel_1,
                ..
            } => (
                i64::from(*var_bord_0),
                i64::from(*var_bord_1) + n,
                rel_0.clone(),
                rel_1.clone(),
            ),
        };
        let n_rel_lead = rel_lead.len();
        if n_rel_lead + rel_trail.len() + 1 != le {
            return None;
        }
        Some(
            (0..=le)
                .map(|l| {
                    if l == 0 {
                        lead
                    } else if l == le {
                        trail
                    } else if l <= n_rel_lead {
                        lead + sum(&rel_lead[..l])
                    } else {
                        trail - sum(&rel_trail[..le - l])
                    }
                })
                .collect(),
        )
    }

    /// `tE`: the borders of the envelopes in time slots, from the frame's
    /// start, `LE + 1` of them (4.6.18.3.3).
    ///
    /// # Panics
    ///
    /// If the grid is not [valid](Self::is_valid).
    pub fn borders(&self) -> Vec<usize> {
        assert!(self.is_valid(), "borders of an invalid grid: {self:?}");
        (self.signed_borders().expect("valid").into_iter())
            .map(|t| t as usize)
            .collect()
    }

    /// `middleBorder` (Table 4.193), signed, as a pointer beyond the
    /// envelopes gives one out of the grid, which [`Self::is_valid`]
    /// refuses.
    fn middle_border(&self) -> i64 {
        let le = self.envelopes() as i64;
        match self {
            Self::FixFix { .. } => le / 2,
            Self::VarFix { pointer, .. } => match pointer {
                0 => 1,
                1 => le - 1,
                p => i64::from(*p) - 1,
            },
            Self::FixVar { pointer, .. } | Self::VarVar { pointer, .. } => match pointer {
                0 | 1 => le - 1,
                p => le + 1 - i64::from(*p),
            },
        }
    }

    /// `tQ`: the borders of the noise floors in time slots, `LQ + 1` of
    /// them (4.6.18.3.3).
    pub fn noise_borders(&self) -> Vec<usize> {
        let t = self.borders();
        if self.envelopes() == 1 {
            vec![t[0], t[1]]
        } else {
            vec![t[0], t[self.middle_border() as usize], t[self.envelopes()]]
        }
    }

    /// Writes `sbr_grid()`.
    ///
    /// # Panics
    ///
    /// If the grid is not [valid](Self::is_valid): a caller's error.
    pub fn write(&self, w: &mut BitWriter) {
        assert!(self.is_valid(), "an invalid grid: {self:?}");
        let rel = |w: &mut BitWriter, rel: &[u8]| {
            for &r in rel {
                w.write(u32::from(r / 2 - 1), 2);
            }
        };
        match self {
            Self::FixFix {
                envelopes,
                freq_res,
            } => {
                w.write(0, 2);
                w.write(envelopes.trailing_zeros(), 2);
                w.write_bool(*freq_res);
            }
            Self::FixVar {
                var_bord,
                rel: r,
                pointer,
                freq_res,
            } => {
                w.write(1, 2);
                w.write(u32::from(*var_bord), 2);
                w.write(r.len() as u32, 2);
                rel(w, r);
                w.write(u32::from(*pointer), ptr_bits(r.len() + 1));
                for &f in freq_res.iter().rev() {
                    w.write_bool(f);
                }
            }
            Self::VarFix {
                var_bord,
                rel: r,
                pointer,
                freq_res,
            } => {
                w.write(2, 2);
                w.write(u32::from(*var_bord), 2);
                w.write(r.len() as u32, 2);
                rel(w, r);
                w.write(u32::from(*pointer), ptr_bits(r.len() + 1));
                for &f in freq_res {
                    w.write_bool(f);
                }
            }
            Self::VarVar {
                var_bord_0,
                var_bord_1,
                rel_0,
                rel_1,
                pointer,
                freq_res,
            } => {
                w.write(3, 2);
                w.write(u32::from(*var_bord_0), 2);
                w.write(u32::from(*var_bord_1), 2);
                w.write(rel_0.len() as u32, 2);
                w.write(rel_1.len() as u32, 2);
                rel(w, rel_0);
                rel(w, rel_1);
                w.write(u32::from(*pointer), ptr_bits(self.envelopes()));
                for &f in freq_res {
                    w.write_bool(f);
                }
            }
        }
    }
}

/// The data of a channel of a frame, as coded: how each envelope and
/// noise floor is delta coded, the levels of inverse filtering, the
/// envelopes' and noise floors' values as sent, and the sinusoids added.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelData {
    /// `bs_df_env`: each envelope delta coded in time where set.
    pub df_env: Vec<bool>,
    /// `bs_df_noise`.
    pub df_noise: Vec<bool>,
    /// `bs_invf_mode` of each noise floor band; in a coupled pair, of the
    /// first channel only.
    pub invf: Vec<u8>,
    /// `bs_data_env` of each envelope: where it is delta coded in
    /// frequency, its first value is the start value.
    pub envelopes: Vec<Vec<i32>>,
    /// `bs_data_noise` of each noise floor, alike.
    pub noise: Vec<Vec<i32>>,
    /// `bs_add_harmonic` of each band of high resolution, if any is set.
    pub add_harmonic: Option<Vec<bool>>,
}

/// The `sbr_data()` of an element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElementData {
    /// `sbr_single_channel_element()`.
    Single(Grid, ChannelData),
    /// `sbr_channel_pair_element()` with `bs_coupling` set: one grid, the
    /// first channel the level and the second the balance.
    Coupled(Grid, [ChannelData; 2]),
    /// `sbr_channel_pair_element()` without coupling.
    Independent([Grid; 2], [ChannelData; 2]),
}

/// The Huffman tables of a channel's envelopes and noise floors (Tables
/// 4.77 and 4.78): of the balance where `balance`, in steps of 3.0 dB
/// where `amp_res`, and the start value's bits.
///
/// Spec reading: the syntax codes a value in frequency with the `f_`
/// table where `bs_df_env` or `bs_df_noise` is 0, and in time with the
/// `t_` table where it is 1 (Tables 4.77 and 4.78), while Table 4.A.78
/// lists each `t_` table beside a flag of 0 and each `f_` table beside a
/// flag of 1. The syntax is followed, as the decoding of 4.6.18.3.4 is,
/// in which a flag of 0 codes the first value whole and the rest from
/// the band below. And where the syntax gives a codeword `1..18` bits,
/// the tables of 4.A.6.1 are followed, some of whose codewords are 19 and
/// 20 bits long (see `tables`).
struct Codebooks {
    t_env: HuffmanTable,
    f_env: HuffmanTable,
    env_start_bits: u32,
    t_noise: HuffmanTable,
    f_noise: HuffmanTable,
}

impl Codebooks {
    fn new(balance: bool, amp_res: bool) -> Self {
        let (t_env, f_env, env_start_bits) = match (balance, amp_res) {
            (true, true) => (T_ENV_BAL_3_0DB, F_ENV_BAL_3_0DB, 5),
            (true, false) => (T_ENV_BAL_1_5DB, F_ENV_BAL_1_5DB, 6),
            (false, true) => (T_ENV_3_0DB, F_ENV_3_0DB, 6),
            (false, false) => (T_ENV_1_5DB, F_ENV_1_5DB, 7),
        };
        let (t_noise, f_noise) = if balance {
            (T_NOISE_BAL_3_0DB, F_NOISE_BAL_3_0DB)
        } else {
            (T_NOISE_3_0DB, F_NOISE_3_0DB)
        };
        Self {
            t_env,
            f_env,
            env_start_bits,
            t_noise,
            f_noise,
        }
    }
}

/// The bits of `value` in `table`.
fn huffman(w: &mut BitWriter, table: &HuffmanTable, value: i32) {
    let codeword = table.codeword(value);
    w.write(codeword.bits, codeword.len);
}

/// The number of bits `value` takes in `table`, or `None` beyond its
/// largest absolute value.
pub fn huffman_len(table: &HuffmanTable, value: i32) -> Option<u32> {
    (value.abs() <= table.lav).then(|| table.codeword(value).len)
}

impl ChannelData {
    fn write_dtdf(&self, w: &mut BitWriter) {
        for &df in self.df_env.iter().chain(&self.df_noise) {
            w.write_bool(df);
        }
    }

    fn write_invf(&self, w: &mut BitWriter) {
        for &mode in &self.invf {
            w.write(u32::from(mode), 2);
        }
    }

    /// Writes `sbr_envelope()`.
    fn write_envelope(&self, w: &mut BitWriter, books: &Codebooks) {
        for (values, &df) in self.envelopes.iter().zip(&self.df_env) {
            if df {
                for &v in values {
                    huffman(w, &books.t_env, v);
                }
            } else {
                w.write(values[0] as u32, books.env_start_bits);
                for &v in &values[1..] {
                    huffman(w, &books.f_env, v);
                }
            }
        }
    }

    /// Writes `sbr_noise()`.
    fn write_noise(&self, w: &mut BitWriter, books: &Codebooks) {
        for (values, &df) in self.noise.iter().zip(&self.df_noise) {
            if df {
                for &v in values {
                    huffman(w, &books.t_noise, v);
                }
            } else {
                w.write(values[0] as u32, 5);
                for &v in &values[1..] {
                    huffman(w, &books.f_noise, v);
                }
            }
        }
    }

    fn write_add_harmonic_flag(&self, w: &mut BitWriter) {
        w.write_bool(self.add_harmonic.is_some());
    }

    /// Writes `sbr_sinusoidal_coding()`, if any sinusoid is added.
    fn write_sinusoids(&self, w: &mut BitWriter) {
        for &flag in self.add_harmonic.iter().flatten() {
            w.write_bool(flag);
        }
    }
}

impl ElementData {
    /// `bs_amp_res` as the envelopes are coded with it, after the grids
    /// (Table 4.74), from the header's `amp_res`: 0 where a grid is a
    /// `FIXFIX` frame of one envelope.
    ///
    /// Spec gap: `sbr_channel_pair_element()` takes `bs_amp_res` as an
    /// argument (Table 4.71), and `sbr_grid(ch)` sets an unindexed
    /// `bs_amp_res` to 0 for a channel's `FIXFIX` frame of one envelope,
    /// before the `sbr_envelope()`s of both channels of a pair without
    /// coupling read it. Whether the value set holds for the element, so
    /// for both channels, or for the channel whose grid set it, the syntax
    /// does not settle. The encoder does not rely on either reading: with a
    /// header of 3.0 dB steps, the grids of a pair without coupling agree
    /// on whether they set it (see [`Self::amp_res_is_unambiguous`]), so
    /// that both readings give each channel the same steps.
    pub fn amp_res(&self, header_amp_res: bool) -> bool {
        let grids: &[Grid] = match self {
            Self::Single(grid, _) | Self::Coupled(grid, _) => std::slice::from_ref(grid),
            Self::Independent(grids, _) => grids,
        };
        header_amp_res && !grids.iter().any(Grid::forces_fine_steps)
    }

    /// Whether every reading of `bs_amp_res` gives the envelopes of each
    /// channel the same steps (see [`Self::amp_res`]): with a header of
    /// 3.0 dB steps, the grids of a pair without coupling are both, or
    /// neither, `FIXFIX` frames of one envelope.
    pub fn amp_res_is_unambiguous(&self, header_amp_res: bool) -> bool {
        match self {
            Self::Independent([g0, g1], _) if header_amp_res => {
                g0.forces_fine_steps() == g1.forces_fine_steps()
            }
            _ => true,
        }
    }

    /// Writes `sbr_data()`, of the envelopes coded in steps of 3.0 dB
    /// where the header's `amp_res` is set, its extended data carrying `ps`
    /// where given.
    ///
    /// # Panics
    ///
    /// If `bs_amp_res` would not be [unambiguous](Self::amp_res_is_unambiguous),
    /// a grid is not [valid](Grid::is_valid), `ps` is given for a pair or
    /// takes more than [`MAX_PS_BITS`]: a caller's error.
    pub fn write(&self, w: &mut BitWriter, header_amp_res: bool, ps: Option<&PsData>) {
        assert!(
            self.amp_res_is_unambiguous(header_amp_res),
            "a pair without coupling whose grids disagree on bs_amp_res"
        );
        assert!(
            ps.is_none() || matches!(self, Self::Single(..)),
            "parametric stereo in a pair"
        );
        let amp_res = self.amp_res(header_amp_res);
        w.write_bool(false); // bs_data_extra
        match self {
            Self::Single(grid, c) => {
                let books = Codebooks::new(false, amp_res);
                grid.write(w);
                c.write_dtdf(w);
                c.write_invf(w);
                c.write_envelope(w, &books);
                c.write_noise(w, &books);
                c.write_add_harmonic_flag(w);
                c.write_sinusoids(w);
            }
            Self::Coupled(grid, [c0, c1]) => {
                w.write_bool(true); // bs_coupling
                grid.write(w);
                c0.write_dtdf(w);
                c1.write_dtdf(w);
                c0.write_invf(w);
                let (level, balance) = (
                    Codebooks::new(false, amp_res),
                    Codebooks::new(true, amp_res),
                );
                c0.write_envelope(w, &level);
                c0.write_noise(w, &level);
                c1.write_envelope(w, &balance);
                c1.write_noise(w, &balance);
                c0.write_add_harmonic_flag(w);
                c0.write_sinusoids(w);
                c1.write_add_harmonic_flag(w);
                c1.write_sinusoids(w);
            }
            Self::Independent([g0, g1], [c0, c1]) => {
                w.write_bool(false); // bs_coupling
                let books = Codebooks::new(false, amp_res);
                g0.write(w);
                g1.write(w);
                c0.write_dtdf(w);
                c1.write_dtdf(w);
                c0.write_invf(w);
                c1.write_invf(w);
                c0.write_envelope(w, &books);
                c1.write_envelope(w, &books);
                c0.write_noise(w, &books);
                c1.write_noise(w, &books);
                c0.write_add_harmonic_flag(w);
                c0.write_sinusoids(w);
                c1.write_add_harmonic_flag(w);
                c1.write_sinusoids(w);
            }
        }
        match ps {
            Some(ps) => write_ps_extension(w, ps),
            None => w.write_bool(false), // bs_extended_data
        }
    }

    /// Checks that the data fits the tables of `bands`: [valid](Grid::is_valid)
    /// grids, of no more envelopes than 4.6.18.3.6 allows, as many values
    /// as the bands of each envelope and noise floor, levels for each
    /// noise band, flags for each band of high resolution.
    pub fn fits(&self, bands: &BandTables) -> bool {
        let channel_fits = |grid: &Grid, c: &ChannelData, invf: bool| {
            let le = grid.envelopes();
            let lq = grid.noise_floors();
            grid.is_valid()
                && c.df_env.len() == le
                && c.envelopes.len() == le
                && (c.envelopes.iter().enumerate())
                    .all(|(l, e)| e.len() == bands.envelope(grid.freq_res(l)).len() - 1)
                && c.df_noise.len() == lq
                && c.noise.len() == lq
                && c.noise.iter().all(|q| q.len() == bands.n_q())
                && (!invf || c.invf.len() == bands.n_q())
                && (c.add_harmonic.as_ref()).is_none_or(|h| h.len() == bands.n_high())
        };
        match self {
            Self::Single(grid, c) => channel_fits(grid, c, true),
            Self::Coupled(grid, [c0, c1]) => {
                channel_fits(grid, c0, true) && channel_fits(grid, c1, false)
            }
            Self::Independent([g0, g1], [c0, c1]) => {
                channel_fits(g0, c0, true) && channel_fits(g1, c1, true)
            }
        }
    }
}

/// The most bits of `ps_data()` an `sbr_extension()` holds: of
/// `bs_extension_size` 15 and `bs_esc_count` 255, 270 bytes, less
/// `bs_extension_id`'s 2 bits.
pub const MAX_PS_BITS: u32 = 8 * (15 + 255) - 2;

/// The bits of the extended data that carries `ps` (Table 4.70): its flag
/// `bs_extended_data`, `bs_extension_size`, and `bs_esc_count` where the
/// size needs it, then `bs_extension_id` `EXTENSION_ID_PS`, `ps_data()`
/// and the `bs_fill_bits` that fill its bytes.
pub fn ps_extension_bits(ps: &PsData) -> u32 {
    let cnt = (2 + ps.bits()).div_ceil(8);
    1 + 4 + if cnt >= 15 { 8 } else { 0 } + 8 * cnt
}

/// Writes the extended data that carries `ps` (see [`ps_extension_bits`]).
///
/// Spec reading: an extension of `cnt` bytes holds a `ps_data()` of
/// `8 * cnt - 2` bits at most, and of more than `8 * cnt - 10`, so that no
/// more than 7 bits are left after it: a decoder that reads `sbr_extension()`
/// while more than 7 are left (Table 4.70) reads no other.
fn write_ps_extension(w: &mut BitWriter, ps: &PsData) {
    let ps_bits = ps.bits();
    assert!(ps_bits <= MAX_PS_BITS, "a ps_data() of {ps_bits} bits");
    let cnt = (2 + ps_bits).div_ceil(8);
    w.write_bool(true); // bs_extended_data
    if cnt >= 15 {
        w.write(15, 4);
        w.write(cnt - 15, 8);
    } else {
        w.write(cnt, 4);
    }
    w.write(EXTENSION_ID_PS, 2);
    let start = w.bit_len();
    ps.write(w);
    debug_assert_eq!(w.bit_len() - start, ps.bits() as usize);
    for _ in 2 + ps_bits..8 * cnt {
        w.write_bool(false); // bs_fill_bits
    }
}

/// `extension_type` `EXT_SBR_DATA` (Table 4.127).
pub const EXT_SBR_DATA: u32 = 0b1101;

/// Why [`write_extension_data`] refuses a payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmpResError {
    /// The `amp_res` given is not that of the header written: the decoder
    /// reads `sbr_data()` with the header's (Table 4.67).
    NotTheHeaders,
    /// The data's `bs_amp_res` would not be
    /// [unambiguous](ElementData::amp_res_is_unambiguous).
    Ambiguous,
}

/// Writes the bits of `sbr_extension_data()` without a CRC, for an
/// element of `data`, with `header` where one is sent, up to the
/// `bs_fill_bits` that align it: `bs_header_flag`, `sbr_header()` and
/// `sbr_data()`, with `ps` in its extended data where given. `amp_res` is
/// that of the header in force, which a header sent sets; or why it cannot
/// be written, with nothing written.
pub fn write_extension_data(
    w: &mut BitWriter,
    header: Option<&Header>,
    amp_res: bool,
    data: &ElementData,
    ps: Option<&PsData>,
) -> Result<(), AmpResError> {
    if header.is_some_and(|h| h.amp_res != amp_res) {
        return Err(AmpResError::NotTheHeaders);
    }
    if !data.amp_res_is_unambiguous(amp_res) {
        return Err(AmpResError::Ambiguous);
    }
    w.write_bool(header.is_some());
    if let Some(header) = header {
        header.write(w);
    }
    data.write(w, amp_res, ps);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixfix_borders() {
        let grid = |envelopes| Grid::FixFix {
            envelopes,
            freq_res: true,
        };
        assert_eq!(grid(1).borders(), [0, 16]);
        assert_eq!(grid(2).borders(), [0, 8, 16]);
        assert_eq!(grid(4).borders(), [0, 4, 8, 12, 16]);
        assert_eq!(grid(1).noise_borders(), [0, 16]);
        assert_eq!(grid(4).noise_borders(), [0, 8, 16]);
    }

    #[test]
    fn variable_borders() {
        // FIXVAR: to 2 past the end, the borders 4 and 6 before it.
        let grid = Grid::FixVar {
            var_bord: 2,
            rel: vec![4, 6],
            pointer: 2,
            freq_res: vec![true; 3],
        };
        assert_eq!(grid.borders(), [0, 8, 14, 18]);
        // middleBorder = LE + 1 - bs_pointer = 2.
        assert_eq!(grid.noise_borders(), [0, 14, 18]);
        // VARFIX from 3: borders 2 and 4 after it.
        let grid = Grid::VarFix {
            var_bord: 3,
            rel: vec![2, 4],
            pointer: 0,
            freq_res: vec![false; 3],
        };
        assert_eq!(grid.borders(), [3, 5, 9, 16]);
        assert_eq!(grid.noise_borders(), [3, 5, 16]);
        let grid = Grid::VarVar {
            var_bord_0: 1,
            var_bord_1: 3,
            rel_0: vec![4],
            rel_1: vec![8, 2],
            pointer: 1,
            freq_res: vec![true; 4],
        };
        // The trailing borders count back from the trail, the nearest
        // first: 19 - 8, then 19 - 8 - 2.
        assert_eq!(grid.borders(), [1, 5, 9, 11, 19]);
        assert_eq!(grid.noise_borders(), [1, 11, 19]);
    }

    #[test]
    fn the_header_sends_only_extras_that_differ() {
        let bands = BandParameters {
            start_freq: 5,
            stop_freq: 9,
            freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
            alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
            xover_band: 0,
            noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
        };
        let mut w = BitWriter::new();
        Header::new(bands, false).write(&mut w);
        assert_eq!(w.bit_len(), 16);
        let mut w = BitWriter::new();
        let header = Header {
            limiter_gains: 3,
            ..Header::new(bands, true)
        };
        header.write(&mut w);
        assert_eq!(w.bit_len(), 22);
    }

    /// Grids whose fields do not fit, or whose envelopes or noise floors
    /// would be empty, are invalid, and do not fit any tables.
    #[test]
    fn invalid_grids_are_refused() {
        let valid = [
            Grid::FixFix {
                envelopes: 2,
                freq_res: true,
            },
            Grid::FixVar {
                var_bord: 0,
                rel: vec![4, 8],
                pointer: 2,
                freq_res: vec![true; 3],
            },
            Grid::VarFix {
                var_bord: 3,
                rel: vec![2, 2, 2],
                pointer: 4,
                freq_res: vec![false; 4],
            },
        ];
        for grid in &valid {
            assert!(grid.is_valid(), "{grid:?}");
        }
        let invalid = [
            // Three envelopes are not a FIXFIX frame's.
            Grid::FixFix {
                envelopes: 3,
                freq_res: true,
            },
            // To 16 with 8 and 8 before it: the first envelope is empty.
            Grid::FixVar {
                var_bord: 0,
                rel: vec![8, 8],
                pointer: 0,
                freq_res: vec![true; 3],
            },
            // A border of 3 is not one bs_rel_bord codes.
            Grid::FixVar {
                var_bord: 0,
                rel: vec![3],
                pointer: 0,
                freq_res: vec![true; 2],
            },
            // bs_var_bord beyond its 2 bits.
            Grid::VarFix {
                var_bord: 4,
                rel: vec![2],
                pointer: 0,
                freq_res: vec![true; 2],
            },
            // A frequency resolution short.
            Grid::VarFix {
                var_bord: 0,
                rel: vec![2],
                pointer: 0,
                freq_res: vec![true],
            },
            // middleBorder = LE + 1 - 3 = 0: the first noise floor empty.
            Grid::FixVar {
                var_bord: 0,
                rel: vec![4],
                pointer: 3,
                freq_res: vec![true; 2],
            },
            // A pointer beyond the envelopes, past the grid.
            Grid::FixVar {
                var_bord: 0,
                rel: vec![2, 2, 2],
                pointer: 7,
                freq_res: vec![true; 4],
            },
            // A pointer beyond its bits.
            Grid::VarFix {
                var_bord: 0,
                rel: vec![4],
                pointer: 4,
                freq_res: vec![true; 2],
            },
            // Borders that cross: 3 + 8 + 8 past 16.
            Grid::VarVar {
                var_bord_0: 3,
                var_bord_1: 0,
                rel_0: vec![8, 8],
                rel_1: vec![],
                pointer: 0,
                freq_res: vec![true; 3],
            },
            // Six envelopes, beyond 4.6.18.3.6's five.
            Grid::VarVar {
                var_bord_0: 0,
                var_bord_1: 3,
                rel_0: vec![2, 2, 2],
                rel_1: vec![2, 2],
                pointer: 0,
                freq_res: vec![true; 6],
            },
        ];
        let tables = BandTables::new(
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
        .unwrap();
        for grid in invalid {
            assert!(!grid.is_valid(), "{grid:?}");
            let le = grid.envelopes();
            let data = ChannelData {
                df_env: vec![false; le],
                df_noise: vec![false; grid.noise_floors()],
                invf: vec![0; tables.n_q()],
                envelopes: (0..le)
                    .map(|l| {
                        let high = grid.freq_res(l.min(match &grid {
                            Grid::FixFix { .. } => 0,
                            Grid::FixVar { freq_res, .. }
                            | Grid::VarFix { freq_res, .. }
                            | Grid::VarVar { freq_res, .. } => freq_res.len().saturating_sub(1),
                        }));
                        vec![0; tables.envelope(high).len() - 1]
                    })
                    .collect(),
                noise: vec![vec![0; tables.n_q()]; grid.noise_floors()],
                add_harmonic: None,
            };
            assert!(!ElementData::Single(grid, data).fits(&tables));
        }
    }

    /// Under a header of 3.0 dB steps, a pair without coupling whose grids
    /// disagree on setting `bs_amp_res` to 0 is ambiguous, and is not
    /// written; with grids that agree, or a header of 1.5 dB steps, it is
    /// not.
    #[test]
    fn a_pair_of_grids_that_disagree_on_amp_res_is_ambiguous() {
        let fixfix = |envelopes| Grid::FixFix {
            envelopes,
            freq_res: true,
        };
        let channel = ChannelData {
            df_env: Vec::new(),
            df_noise: Vec::new(),
            invf: Vec::new(),
            envelopes: Vec::new(),
            noise: Vec::new(),
            add_harmonic: None,
        };
        let pair = |a, b| {
            ElementData::Independent([fixfix(a), fixfix(b)], [channel.clone(), channel.clone()])
        };
        assert!(!pair(1, 4).amp_res_is_unambiguous(true));
        assert!(!pair(2, 1).amp_res_is_unambiguous(true));
        assert!(pair(1, 4).amp_res_is_unambiguous(false));
        assert!(pair(1, 1).amp_res_is_unambiguous(true));
        assert!(pair(2, 4).amp_res_is_unambiguous(true));
        assert!(pair(2, 4).amp_res(true));
        assert!(!pair(1, 1).amp_res(true));
        let coupled = ElementData::Coupled(fixfix(1), [channel.clone(), channel]);
        assert!(coupled.amp_res_is_unambiguous(true));
    }

    /// A payload is not written with an `amp_res` other than that of the
    /// header written with it, nor where it is ambiguous; nothing of it is.
    #[test]
    fn a_payload_is_written_with_its_headers_unambiguous_amp_res() {
        let bands = BandParameters {
            start_freq: 5,
            stop_freq: 9,
            freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
            alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
            xover_band: 0,
            noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
        };
        let tables = BandTables::new(44_100, bands).unwrap();
        let fixfix = |envelopes| Grid::FixFix {
            envelopes,
            freq_res: true,
        };
        let channel = |envelopes: usize| ChannelData {
            df_env: vec![false; envelopes],
            df_noise: vec![false; if envelopes > 1 { 2 } else { 1 }],
            invf: vec![0; tables.n_q()],
            envelopes: vec![vec![0; tables.n_high()]; envelopes],
            noise: vec![vec![0; tables.n_q()]; if envelopes > 1 { 2 } else { 1 }],
            add_harmonic: None,
        };
        let pair =
            |a, b| ElementData::Independent([fixfix(a), fixfix(b)], [channel(a), channel(b)]);
        let header = |amp_res| Header {
            amp_res,
            ..Header::new(bands, false)
        };
        let write = |header: Option<&Header>, amp_res, data: &ElementData| {
            let mut w = BitWriter::new();
            let written = write_extension_data(&mut w, header, amp_res, data, None);
            (written, w.bit_len())
        };
        let (fine, coarse) = (header(false), header(true));
        for data in [pair(2, 4), pair(1, 1)] {
            assert_eq!(
                write(Some(&coarse), false, &data),
                (Err(AmpResError::NotTheHeaders), 0)
            );
            assert_eq!(
                write(Some(&fine), true, &data),
                (Err(AmpResError::NotTheHeaders), 0)
            );
            assert!(write(Some(&coarse), true, &data).0.is_ok());
            assert!(write(None, true, &data).0.is_ok());
        }
        for header in [Some(&coarse), None] {
            assert_eq!(
                write(header, true, &pair(1, 4)),
                (Err(AmpResError::Ambiguous), 0)
            );
        }
        assert!(write(Some(&fine), false, &pair(1, 4)).0.is_ok());
    }
}

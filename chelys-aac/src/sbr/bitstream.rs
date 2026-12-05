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

/// `numTimeSlots` of a frame of 1024 samples (4.6.18.2.6).
pub const TIME_SLOTS: usize = 16;

/// `RATE`, the QMF subband samples of a time slot (4.6.18.2.5).
pub const RATE: usize = 2;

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
    pub fn write(&self, w: &mut BitWriter) {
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

    /// `tE`: the borders of the envelopes in time slots, from the frame's
    /// start, `LE + 1` of them (4.6.18.3.3).
    pub fn borders(&self) -> Vec<usize> {
        let n = TIME_SLOTS;
        let le = self.envelopes();
        let (lead, trail, rel_lead, rel_trail): (usize, usize, Vec<usize>, Vec<usize>) = match self
        {
            Self::FixFix { envelopes, .. } => {
                let step = (n as f64 / *envelopes as f64).round() as usize;
                (0, n, vec![step; envelopes - 1], Vec::new())
            }
            Self::FixVar { var_bord, rel, .. } => (
                0,
                usize::from(*var_bord) + n,
                Vec::new(),
                rel.iter().map(|&r| usize::from(r)).collect(),
            ),
            Self::VarFix { var_bord, rel, .. } => (
                usize::from(*var_bord),
                n,
                rel.iter().map(|&r| usize::from(r)).collect(),
                Vec::new(),
            ),
            Self::VarVar {
                var_bord_0,
                var_bord_1,
                rel_0,
                rel_1,
                ..
            } => (
                usize::from(*var_bord_0),
                usize::from(*var_bord_1) + n,
                rel_0.iter().map(|&r| usize::from(r)).collect(),
                rel_1.iter().map(|&r| usize::from(r)).collect(),
            ),
        };
        let n_rel_lead = rel_lead.len();
        (0..=le)
            .map(|l| {
                if l == 0 {
                    lead
                } else if l == le {
                    trail
                } else if l <= n_rel_lead {
                    lead + rel_lead[..l].iter().sum::<usize>()
                } else {
                    trail - rel_trail[..le - l].iter().sum::<usize>()
                }
            })
            .collect()
    }

    /// `middleBorder` (Table 4.193).
    fn middle_border(&self) -> usize {
        let le = self.envelopes();
        match self {
            Self::FixFix { .. } => le / 2,
            Self::VarFix { pointer, .. } => match pointer {
                0 => 1,
                1 => le - 1,
                p => usize::from(*p) - 1,
            },
            Self::FixVar { pointer, .. } | Self::VarVar { pointer, .. } => match pointer {
                0 | 1 => le - 1,
                p => le + 1 - usize::from(*p),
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
            vec![t[0], t[self.middle_border()], t[self.envelopes()]]
        }
    }

    /// Writes `sbr_grid()`.
    pub fn write(&self, w: &mut BitWriter) {
        let ptr_bits = |le: usize| usize::BITS - le.leading_zeros();
        let rel = |w: &mut BitWriter, rel: &[u8]| {
            for &r in rel {
                debug_assert!(matches!(r, 2 | 4 | 6 | 8), "a relative border of {r}");
                w.write(u32::from(r / 2 - 1), 2);
            }
        };
        match self {
            Self::FixFix {
                envelopes,
                freq_res,
            } => {
                w.write(0, 2);
                debug_assert!(matches!(envelopes, 1 | 2 | 4));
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
    /// (Table 4.74), from the header's `amp_res`.
    ///
    /// Spec reading: `sbr_grid()` sets `bs_amp_res` to 0 for a `FIXFIX`
    /// frame of one envelope, after which a pair's `sbr_envelope()`s read
    /// it. As the syntax has it, the value holds for every envelope of the
    /// element read after the grid that set it, those of both channels of
    /// a pair without coupling among them.
    pub fn amp_res(&self, header_amp_res: bool) -> bool {
        let grids: &[Grid] = match self {
            Self::Single(grid, _) | Self::Coupled(grid, _) => std::slice::from_ref(grid),
            Self::Independent(grids, _) => grids,
        };
        header_amp_res && !grids.iter().any(Grid::forces_fine_steps)
    }

    /// Writes `sbr_data()`, of the envelopes coded in steps of 3.0 dB
    /// where the header's `amp_res` is set.
    pub fn write(&self, w: &mut BitWriter, header_amp_res: bool) {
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
        w.write_bool(false); // bs_extended_data
    }

    /// Checks that the data fits the tables of `bands`: no more envelopes
    /// than 4.6.18.3.6 allows, as many values as the bands of each
    /// envelope and noise floor, levels for each noise band, flags for
    /// each band of high resolution.
    pub fn fits(&self, bands: &BandTables) -> bool {
        let channel_fits = |grid: &Grid, c: &ChannelData, invf: bool| {
            let le = grid.envelopes();
            let lq = grid.noise_floors();
            let most = if matches!(grid, Grid::VarVar { .. }) {
                5
            } else {
                4
            };
            le <= most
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

/// `extension_type` `EXT_SBR_DATA` (Table 4.127).
pub const EXT_SBR_DATA: u32 = 0b1101;

/// Writes the bits of `sbr_extension_data()` without a CRC, for an
/// element of `data`, with `header` where one is sent, up to the
/// `bs_fill_bits` that align it: `bs_header_flag`, `sbr_header()` and
/// `sbr_data()`. `amp_res` is that of the header in force.
pub fn write_extension_data(
    w: &mut BitWriter,
    header: Option<&Header>,
    amp_res: bool,
    data: &ElementData,
) {
    w.write_bool(header.is_some());
    if let Some(header) = header {
        header.write(w);
    }
    data.write(w, amp_res);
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
}

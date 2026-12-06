// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The writer of `ps_data()` (ISO/IEC 14496-3, 8.4.2, Tables 8.9, 8.11 and
//! 8.12), which an `sbr_extension()` of `bs_extension_id` `EXTENSION_ID_PS`
//! carries (Annex 8.A.2, Table 8.A.1): of IID and ICC only, with no
//! extension layer, so that a decoder of the baseline version (8.A.4)
//! decodes all of it.

use chelys_core::__private::bitstream::BitWriter;

use super::tables::{
    ICC_DF, ICC_DT, IID_DF, IID_DF_FINE, IID_DT, IID_DT_FINE, NR_ICC_PAR, NR_IID_PAR,
};
use crate::sbr::tables::HuffmanTable;

/// `bs_extension_id` `EXTENSION_ID_PS` (Table 4.118).
pub const EXTENSION_ID_PS: u32 = 2;

/// The configuration of a stream's IID and ICC parameters, which a PS
/// header sends: `iid_mode` (Table 8.24) and `icc_mode` (Table 8.27).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub iid_mode: u8,
    pub icc_mode: u8,
}

impl Config {
    /// Whether a decoder of the baseline version (8.A.4) reconstructs
    /// what it sends as the full tool does: IID and ICC in 10 or 20
    /// stereo bands (`iid_mode` 0, 1, 3 or 4, `icc_mode` 0 or 1), the
    /// latter mixed by procedure Ra (Table 8.27).
    pub fn is_baseline(&self) -> bool {
        matches!(self.iid_mode, 0 | 1 | 3 | 4) && matches!(self.icc_mode, 0 | 1)
    }

    /// The IID parameters of an envelope, `nr_iid_par`.
    pub fn iid_bands(&self) -> usize {
        NR_IID_PAR[usize::from(self.iid_mode)].expect("an iid_mode not reserved")
    }

    /// The ICC parameters of an envelope, `nr_icc_par`.
    pub fn icc_bands(&self) -> usize {
        NR_ICC_PAR[usize::from(self.icc_mode)].expect("an icc_mode not reserved")
    }

    /// Whether IID is quantized on the fine grid (Table 8.26), `iid_quant`.
    pub fn fine(&self) -> bool {
        self.iid_mode >= 3
    }

    /// The largest absolute IID index (Table 8.24).
    pub fn iid_lav(&self) -> i32 {
        if self.fine() { 15 } else { 7 }
    }

    /// The Huffman tables of IID: in frequency and in time.
    pub fn iid_tables(&self) -> (HuffmanTable, HuffmanTable) {
        if self.fine() {
            (IID_DF_FINE, IID_DT_FINE)
        } else {
            (IID_DF, IID_DT)
        }
    }
}

/// The parameters of one kind of an envelope, as coded: `dt` where they
/// are differences in time from the envelope before (`iid_dt` or
/// `icc_dt`), and the differences, the first from 0 where in frequency.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Envelope {
    pub dt: bool,
    pub values: Vec<i32>,
}

impl Envelope {
    /// The indices this envelope decodes to, after `before`, those of the
    /// envelope before; 0 where there is none (8.5.2).
    pub fn indices(&self, before: Option<&[i32]>) -> Vec<i32> {
        let mut out = Vec::with_capacity(self.values.len());
        for (b, &v) in self.values.iter().enumerate() {
            let base = if self.dt {
                before.map_or(0, |p| p[b])
            } else if b == 0 {
                0
            } else {
                out[b - 1]
            };
            out.push(base + v);
        }
        out
    }

    /// The envelope of `indices`, in time from `before` where `dt`, else in
    /// frequency.
    pub fn of(indices: &[i32], before: Option<&[i32]>, dt: bool) -> Self {
        let values = (indices.iter().enumerate())
            .map(|(b, &i)| match (dt, before) {
                (true, Some(p)) => i - p[b],
                (true, None) => i,
                (false, _) if b == 0 => i,
                (false, _) => i - indices[b - 1],
            })
            .collect();
        Self { dt, values }
    }

    /// Its codewords' bits in `df`, its tables in frequency, or `dt`, in
    /// time.
    pub fn bits(&self, (df, dt): (HuffmanTable, HuffmanTable)) -> u32 {
        let table = if self.dt { dt } else { df };
        self.values.iter().map(|&v| table.codeword(v).len).sum()
    }

    fn write(&self, w: &mut BitWriter, (df, dt): (HuffmanTable, HuffmanTable)) {
        w.write_bool(self.dt);
        let table = if self.dt { dt } else { df };
        for &v in &self.values {
            let codeword = table.codeword(v);
            w.write(codeword.bits, codeword.len);
        }
    }
}

/// A `ps_data()` of fixed borders (`frame_class` 0), of IID and ICC both
/// enabled, and no extension layer (`enable_ext` 0).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsData {
    /// The configuration in force, sent where `header` (`enable_ps_header`)
    /// is set.
    pub config: Config,
    pub header: bool,
    /// The IID of each envelope, of 0, 1, 2 or 4 envelopes: none to hold
    /// the parameters before (`num_env` 0, 8.5.2).
    pub iid: Vec<Envelope>,
    /// The ICC of each envelope, as many as of IID.
    pub icc: Vec<Envelope>,
}

impl PsData {
    /// A `ps_data()` that holds the parameters of the one before, without
    /// a header: of 4 bits.
    pub fn hold(config: Config) -> Self {
        Self {
            config,
            header: false,
            iid: Vec::new(),
            icc: Vec::new(),
        }
    }

    /// A `ps_data()` with a header and one envelope whose parameters are
    /// all 0, the channels of equal level and fully coherent, coded in
    /// frequency: one a decoder may start with (8.6.6.2), of bits that do
    /// not depend on the signal.
    pub fn flat_header(config: Config) -> Self {
        Self {
            config,
            header: true,
            iid: vec![Envelope::of(&vec![0; config.iid_bands()], None, false)],
            icc: vec![Envelope::of(&vec![0; config.icc_bands()], None, false)],
        }
    }

    /// `num_env_idx` of `frame_class` 0 (Table 8.29).
    fn num_env_idx(&self) -> u32 {
        match self.iid.len() {
            0 => 0,
            1 => 1,
            2 => 2,
            4 => 3,
            n => panic!("{n} envelopes of fixed borders"),
        }
    }

    /// Whether it can be written: as many envelopes of IID as of ICC, of
    /// 0, 1, 2 or 4, each of the configuration's parameters, within their
    /// tables; a header in a baseline configuration.
    pub fn is_valid(&self) -> bool {
        let fits = |e: &Envelope, bands: usize, (df, dt): (HuffmanTable, HuffmanTable)| {
            let lav = if e.dt { dt.lav } else { df.lav };
            e.values.len() == bands && e.values.iter().all(|v| v.abs() <= lav)
        };
        self.config.is_baseline()
            && matches!(self.iid.len(), 0 | 1 | 2 | 4)
            && self.icc.len() == self.iid.len()
            && (self.iid.iter()).all(|e| fits(e, self.config.iid_bands(), self.config.iid_tables()))
            && (self.icc.iter()).all(|e| fits(e, self.config.icc_bands(), (ICC_DF, ICC_DT)))
    }

    /// Its bits.
    pub fn bits(&self) -> u32 {
        let header = if self.header { 1 + 4 + 4 + 1 } else { 1 };
        let iid: u32 = (self.iid.iter())
            .map(|e| 1 + e.bits(self.config.iid_tables()))
            .sum();
        let icc: u32 = (self.icc.iter())
            .map(|e| 1 + e.bits((ICC_DF, ICC_DT)))
            .sum();
        header + 1 + 2 + iid + icc
    }

    /// Writes it.
    ///
    /// # Panics
    ///
    /// If it is not [valid](Self::is_valid): a caller's error.
    pub fn write(&self, w: &mut BitWriter) {
        assert!(self.is_valid(), "a ps_data() that cannot be written");
        w.write_bool(self.header); // enable_ps_header
        if self.header {
            w.write_bool(true); // enable_iid
            w.write(u32::from(self.config.iid_mode), 3);
            w.write_bool(true); // enable_icc
            w.write(u32::from(self.config.icc_mode), 3);
            w.write_bool(false); // enable_ext
        }
        w.write_bool(false); // frame_class
        w.write(self.num_env_idx(), 2);
        for e in &self.iid {
            e.write(w, self.config.iid_tables());
        }
        for e in &self.icc {
            e.write(w, (ICC_DF, ICC_DT));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_come_back_from_their_envelopes() {
        let before = [0, 1, -2, 3];
        let indices = [2, 2, -1, 5];
        for dt in [false, true] {
            let e = Envelope::of(&indices, Some(&before), dt);
            assert_eq!(e.indices(Some(&before)), indices);
        }
        assert_eq!(Envelope::of(&indices, None, false).values, [2, 0, -3, 6]);
        assert_eq!(
            Envelope::of(&indices, Some(&before), true).values,
            [2, 1, 1, 2]
        );
    }

    #[test]
    fn a_hold_is_of_four_bits() {
        let data = PsData::hold(Config {
            iid_mode: 1,
            icc_mode: 1,
        });
        let mut w = BitWriter::new();
        data.write(&mut w);
        assert_eq!(w.bit_len(), 4);
        assert_eq!(data.bits(), 4);
    }

    #[test]
    fn the_bits_counted_are_those_written() {
        let config = Config {
            iid_mode: 0,
            icc_mode: 1,
        };
        let iid = Envelope::of(&[0, 1, 2, 3, 4, 5, 6, 7, -7, 0], None, false);
        let icc = Envelope::of(&[0; 20], None, false);
        let data = PsData {
            config,
            header: true,
            iid: vec![iid.clone(), iid],
            icc: vec![icc.clone(), Envelope { dt: true, ..icc }],
        };
        let mut w = BitWriter::new();
        data.write(&mut w);
        assert_eq!(w.bit_len() as u32, data.bits());
    }

    #[test]
    fn only_baseline_configurations_are_valid() {
        let data = |iid_mode, icc_mode| PsData::hold(Config { iid_mode, icc_mode });
        assert!(data(1, 1).is_valid());
        assert!(data(3, 0).is_valid());
        assert!(!data(2, 1).is_valid());
        assert!(!data(1, 3).is_valid());
    }
}

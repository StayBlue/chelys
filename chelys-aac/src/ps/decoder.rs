// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! A reader of `ps_data()` (ISO/IEC 14496-3, 8.4.2, Tables 8.9 to 8.12),
//! written from its syntax apart from the encoder, for tests to read what
//! it writes: of what the encoder writes only, IID and ICC without an
//! extension layer, of fixed borders.

use super::bitstream::{Config, Envelope, PsData};
use super::tables::{ICC_DF, ICC_DT, NUM_ENV};
use crate::noiseless::decoder::BitReader;
use crate::sbr::tables::HuffmanTable;

/// Reads a codeword of `table` bit by bit, and gives its value.
fn huffman(r: &mut BitReader, table: &HuffmanTable) -> i32 {
    let (mut bits, mut len) = (0, 0);
    loop {
        bits = (bits << 1) | r.read(1);
        len += 1;
        assert!(len <= 20, "no codeword matches");
        if let Some(index) = (table.codewords.iter()).position(|c| c.len == len && c.bits == bits) {
            return index as i32 - table.lav;
        }
    }
}

fn envelope(r: &mut BitReader, bands: usize, (df, dt): (HuffmanTable, HuffmanTable)) -> Envelope {
    let is_dt = r.read(1) == 1;
    let table = if is_dt { dt } else { df };
    Envelope {
        dt: is_dt,
        values: (0..bands).map(|_| huffman(r, &table)).collect(),
    }
}

/// Reads a `ps_data()` with the configuration `previous` in force where it
/// has no header.
///
/// # Panics
///
/// If it is of what the encoder does not write: variable borders, IID or
/// ICC not enabled, an extension layer.
pub fn ps_data(r: &mut BitReader, previous: Option<Config>) -> PsData {
    let header = r.read(1) == 1;
    let config = if header {
        assert_eq!(r.read(1), 1, "enable_iid");
        let iid_mode = r.read(3) as u8;
        assert_eq!(r.read(1), 1, "enable_icc");
        let icc_mode = r.read(3) as u8;
        assert_eq!(r.read(1), 0, "enable_ext");
        Config { iid_mode, icc_mode }
    } else {
        previous.expect("a PS header before")
    };
    assert_eq!(r.read(1), 0, "frame_class");
    let num_env = NUM_ENV[0][r.read(2) as usize];
    let iid = (0..num_env)
        .map(|_| envelope(r, config.iid_bands(), config.iid_tables()))
        .collect();
    let icc = (0..num_env)
        .map(|_| envelope(r, config.icc_bands(), (ICC_DF, ICC_DT)))
        .collect();
    PsData {
        config,
        header,
        iid,
        icc,
    }
}

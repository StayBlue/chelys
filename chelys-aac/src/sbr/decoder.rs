// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! A reader of `sbr_extension_data()` (ISO/IEC 14496-3, Tables 4.67 to
//! 4.79), written from its syntax apart from the encoder, for tests to read
//! what it writes, and of the envelopes and noise floors it codes
//! (4.6.18.3.4 and 4.6.18.3.5).

use super::bitstream::{ChannelData, ElementData, Grid, Header};
use super::frequency::{BandParameters, BandTables};
use super::tables::{
    F_ENV_1_5DB, F_ENV_3_0DB, F_ENV_BAL_1_5DB, F_ENV_BAL_3_0DB, F_NOISE_3_0DB, F_NOISE_BAL_3_0DB,
    HuffmanTable, T_ENV_1_5DB, T_ENV_3_0DB, T_ENV_BAL_1_5DB, T_ENV_BAL_3_0DB, T_NOISE_3_0DB,
    T_NOISE_BAL_3_0DB,
};
use crate::noiseless::decoder::BitReader;
use crate::ps::bitstream::{Config, EXTENSION_ID_PS, PsData};
use crate::ps::decoder::ps_data;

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

/// Reads `sbr_header()`.
pub fn header(r: &mut BitReader) -> Header {
    let amp_res = r.read(1) == 1;
    let start_freq = r.read(4) as u8;
    let stop_freq = r.read(4) as u8;
    let xover_band = r.read(3) as u8;
    assert_eq!(r.read(2), 0, "bs_reserved");
    let (extra_1, extra_2) = (r.read(1) == 1, r.read(1) == 1);
    let mut bands = BandParameters {
        start_freq,
        stop_freq,
        freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
        alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
        xover_band,
        noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
    };
    if extra_1 {
        bands.freq_scale = r.read(2) as u8;
        bands.alter_scale = r.read(1) == 1;
        bands.noise_bands = r.read(2) as u8;
    }
    let mut header = Header::new(bands, amp_res);
    if extra_2 {
        header.limiter_bands = r.read(2) as u8;
        header.limiter_gains = r.read(2) as u8;
        header.interpol_freq = r.read(1) == 1;
        header.smoothing_mode = r.read(1) == 1;
    }
    header
}

/// Reads `sbr_grid()`.
fn grid(r: &mut BitReader) -> Grid {
    let ptr_bits = |le: usize| usize::BITS - le.leading_zeros();
    let rel = |r: &mut BitReader, n: u32| -> Vec<u8> {
        (0..n).map(|_| 2 * r.read(2) as u8 + 2).collect()
    };
    match r.read(2) {
        0 => {
            let envelopes = 1 << r.read(2);
            Grid::FixFix {
                envelopes,
                freq_res: r.read(1) == 1,
            }
        }
        1 => {
            let var_bord = r.read(2) as u8;
            let n = r.read(2);
            let rel = rel(r, n);
            let pointer = r.read(ptr_bits(n as usize + 1)) as u8;
            let mut freq_res: Vec<bool> = (0..=n).map(|_| r.read(1) == 1).collect();
            freq_res.reverse();
            Grid::FixVar {
                var_bord,
                rel,
                pointer,
                freq_res,
            }
        }
        2 => {
            let var_bord = r.read(2) as u8;
            let n = r.read(2);
            let rel = rel(r, n);
            let pointer = r.read(ptr_bits(n as usize + 1)) as u8;
            let freq_res = (0..=n).map(|_| r.read(1) == 1).collect();
            Grid::VarFix {
                var_bord,
                rel,
                pointer,
                freq_res,
            }
        }
        _ => {
            let (var_bord_0, var_bord_1) = (r.read(2) as u8, r.read(2) as u8);
            let (n0, n1) = (r.read(2), r.read(2));
            let rel_0 = rel(r, n0);
            let rel_1 = rel(r, n1);
            let le = (n0 + n1 + 1) as usize;
            let pointer = r.read(ptr_bits(le)) as u8;
            let freq_res = (0..le).map(|_| r.read(1) == 1).collect();
            Grid::VarVar {
                var_bord_0,
                var_bord_1,
                rel_0,
                rel_1,
                pointer,
                freq_res,
            }
        }
    }
}

fn dtdf(r: &mut BitReader, grid: &Grid) -> (Vec<bool>, Vec<bool>) {
    let env = (0..grid.envelopes()).map(|_| r.read(1) == 1).collect();
    let noise = (0..grid.noise_floors()).map(|_| r.read(1) == 1).collect();
    (env, noise)
}

fn invf(r: &mut BitReader, bands: &BandTables) -> Vec<u8> {
    (0..bands.n_q()).map(|_| r.read(2) as u8).collect()
}

/// Reads `sbr_envelope()`.
fn envelope(
    r: &mut BitReader,
    grid: &Grid,
    df: &[bool],
    bands: &BandTables,
    balance: bool,
    amp_res: bool,
) -> Vec<Vec<i32>> {
    let (t, f, start_bits) = match (balance, amp_res) {
        (true, true) => (T_ENV_BAL_3_0DB, F_ENV_BAL_3_0DB, 5),
        (true, false) => (T_ENV_BAL_1_5DB, F_ENV_BAL_1_5DB, 6),
        (false, true) => (T_ENV_3_0DB, F_ENV_3_0DB, 6),
        (false, false) => (T_ENV_1_5DB, F_ENV_1_5DB, 7),
    };
    (0..grid.envelopes())
        .map(|l| {
            let n = bands.envelope(grid.freq_res(l)).len() - 1;
            if df[l] {
                (0..n).map(|_| huffman(r, &t)).collect()
            } else {
                let mut v = vec![r.read(start_bits) as i32];
                v.extend((1..n).map(|_| huffman(r, &f)));
                v
            }
        })
        .collect()
}

/// Reads `sbr_noise()`.
fn noise(
    r: &mut BitReader,
    grid: &Grid,
    df: &[bool],
    bands: &BandTables,
    balance: bool,
) -> Vec<Vec<i32>> {
    let (t, f) = if balance {
        (T_NOISE_BAL_3_0DB, F_NOISE_BAL_3_0DB)
    } else {
        (T_NOISE_3_0DB, F_NOISE_3_0DB)
    };
    (0..grid.noise_floors())
        .map(|l| {
            if df[l] {
                (0..bands.n_q()).map(|_| huffman(r, &t)).collect()
            } else {
                let mut v = vec![r.read(5) as i32];
                v.extend((1..bands.n_q()).map(|_| huffman(r, &f)));
                v
            }
        })
        .collect()
}

fn sinusoids(r: &mut BitReader, bands: &BandTables) -> Option<Vec<bool>> {
    (r.read(1) == 1).then(|| (0..bands.n_high()).map(|_| r.read(1) == 1).collect())
}

/// Reads the `sbr_data()` of an element, a pair where `pair` is set, with
/// the tables and `bs_amp_res` of the header in force.
pub fn data(
    r: &mut BitReader,
    pair: bool,
    bands: &BandTables,
    header_amp_res: bool,
) -> ElementData {
    let (data, ps) = data_with_ps(r, pair, bands, header_amp_res, None);
    assert!(ps.is_none(), "no ps_data()");
    data
}

/// Reads the `sbr_data()` of an element as [`data`] does, and the
/// `ps_data()` its extended data carries, if any, with the PS
/// configuration `ps_previous` in force where it has no PS header; checks
/// that the extension is of `EXTENSION_ID_PS` only, its `bs_fill_bits`
/// zero.
pub fn data_with_ps(
    r: &mut BitReader,
    pair: bool,
    bands: &BandTables,
    header_amp_res: bool,
    ps_previous: Option<Config>,
) -> (ElementData, Option<PsData>) {
    assert_eq!(r.read(1), 0, "bs_data_extra");
    let data = if !pair {
        let g = grid(r);
        let amp_res = header_amp_res && !g.forces_fine_steps();
        let (df_env, df_noise) = dtdf(r, &g);
        let invf = invf(r, bands);
        let envelopes = envelope(r, &g, &df_env, bands, false, amp_res);
        let noise = noise(r, &g, &df_noise, bands, false);
        let add_harmonic = sinusoids(r, bands);
        ElementData::Single(
            g,
            ChannelData {
                df_env,
                df_noise,
                invf,
                envelopes,
                noise,
                add_harmonic,
            },
        )
    } else if r.read(1) == 1 {
        let g = grid(r);
        let amp_res = header_amp_res && !g.forces_fine_steps();
        let (df_env0, df_noise0) = dtdf(r, &g);
        let (df_env1, df_noise1) = dtdf(r, &g);
        let invf = invf(r, bands);
        let env0 = envelope(r, &g, &df_env0, bands, false, amp_res);
        let noise0 = noise(r, &g, &df_noise0, bands, false);
        let env1 = envelope(r, &g, &df_env1, bands, true, amp_res);
        let noise1 = noise(r, &g, &df_noise1, bands, true);
        let h0 = sinusoids(r, bands);
        let h1 = sinusoids(r, bands);
        ElementData::Coupled(
            g,
            [
                ChannelData {
                    df_env: df_env0,
                    df_noise: df_noise0,
                    invf,
                    envelopes: env0,
                    noise: noise0,
                    add_harmonic: h0,
                },
                ChannelData {
                    df_env: df_env1,
                    df_noise: df_noise1,
                    invf: Vec::new(),
                    envelopes: env1,
                    noise: noise1,
                    add_harmonic: h1,
                },
            ],
        )
    } else {
        let (g0, g1) = (grid(r), grid(r));
        // The encoder writes no pair whose grids disagree on bs_amp_res
        // under a header of 3.0 dB steps, which the syntax leaves
        // ambiguous (see `ElementData::amp_res`); with grids that agree,
        // the value is the same for both channels, as read here.
        assert!(
            !header_amp_res || g0.forces_fine_steps() == g1.forces_fine_steps(),
            "a pair without coupling whose grids disagree on bs_amp_res"
        );
        let amp_res = header_amp_res && !g0.forces_fine_steps();
        let (df_env0, df_noise0) = dtdf(r, &g0);
        let (df_env1, df_noise1) = dtdf(r, &g1);
        let (invf0, invf1) = (invf(r, bands), invf(r, bands));
        let env0 = envelope(r, &g0, &df_env0, bands, false, amp_res);
        let env1 = envelope(r, &g1, &df_env1, bands, false, amp_res);
        let noise0 = noise(r, &g0, &df_noise0, bands, false);
        let noise1 = noise(r, &g1, &df_noise1, bands, false);
        let h0 = sinusoids(r, bands);
        let h1 = sinusoids(r, bands);
        ElementData::Independent(
            [g0, g1],
            [
                ChannelData {
                    df_env: df_env0,
                    df_noise: df_noise0,
                    invf: invf0,
                    envelopes: env0,
                    noise: noise0,
                    add_harmonic: h0,
                },
                ChannelData {
                    df_env: df_env1,
                    df_noise: df_noise1,
                    invf: invf1,
                    envelopes: env1,
                    noise: noise1,
                    add_harmonic: h1,
                },
            ],
        )
    };
    if r.read(1) == 0 {
        return (data, None); // bs_extended_data
    }
    let mut cnt = r.read(4) as usize;
    if cnt == 15 {
        cnt += r.read(8) as usize;
    }
    let end = r.position() + 8 * cnt;
    let mut ps = None;
    while end - r.position() > 7 {
        assert_eq!(r.read(2), EXTENSION_ID_PS, "bs_extension_id");
        assert!(ps.is_none(), "one ps_data()");
        ps = Some(ps_data(r, ps_previous));
        assert!(r.position() <= end, "ps_data() past its extension");
    }
    while r.position() < end {
        assert_eq!(r.read(1), 0, "bs_fill_bits");
    }
    (data, ps)
}

/// An `sbr_extension_data()` as read: its header, if it has one, and its
/// data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtensionData {
    pub header: Option<Header>,
    pub data: ElementData,
    pub ps: Option<PsData>,
}

/// Reads the `extension_payload()` of `cnt` bytes at the start of
/// `payload`, of `extension_type` `EXT_SBR_DATA`, for an element that is a
/// pair where `pair` is set, with the header `previous` in force where it
/// has none; and checks that it fills its bytes, its `bs_fill_bits` zero.
/// Gives the frequency band tables of the header in force with it.
pub fn extension_payload(
    payload: &[u8],
    cnt: usize,
    pair: bool,
    fs_sbr: u32,
    previous: Option<&Header>,
) -> (ExtensionData, Header, BandTables) {
    extension_payload_with_ps(payload, cnt, pair, fs_sbr, previous, None)
}

/// Reads an `extension_payload()` as [`extension_payload`] does, with the
/// PS configuration `ps_previous` in force for a `ps_data()` without a PS
/// header.
pub fn extension_payload_with_ps(
    payload: &[u8],
    cnt: usize,
    pair: bool,
    fs_sbr: u32,
    previous: Option<&Header>,
    ps_previous: Option<Config>,
) -> (ExtensionData, Header, BandTables) {
    let mut r = BitReader::new(payload);
    assert_eq!(r.read(4), 0b1101, "EXT_SBR_DATA");
    let header = (r.read(1) == 1).then(|| header(&mut r));
    let current = *header
        .as_ref()
        .or(previous)
        .expect("a header before the data");
    let bands = BandTables::new(fs_sbr, current.bands).expect("tables of the header");
    let (data, ps) = data_with_ps(&mut r, pair, &bands, current.amp_res, ps_previous);
    assert!(data.fits(&bands));
    let end = 8 * cnt;
    assert!(
        r.position() <= end,
        "{} bits past the payload",
        r.position() - end
    );
    assert!(
        end - r.position() < 8,
        "{} bits of fill",
        end - r.position()
    );
    while r.position() < end {
        assert_eq!(r.read(1), 0, "bs_fill_bits");
    }
    (ExtensionData { header, data, ps }, current, bands)
}

/// The values a decoder takes from those sent of a channel's envelopes or
/// noise floors (4.6.18.3.4): each sent value summed in frequency from the
/// start value, or added to the reference in time, times `delta`.
/// `previous` is the frame before's last, mapped to the first's resolution
/// by `reference`, which maps each to the next's.
pub fn values(
    sent: &[Vec<i32>],
    df: &[bool],
    delta: i32,
    previous: Option<Vec<i32>>,
    reference: impl Fn(&[i32], usize) -> Vec<i32>,
) -> Vec<Vec<i32>> {
    let mut out: Vec<Vec<i32>> = Vec::new();
    for (l, (sent, &df)) in sent.iter().zip(df).enumerate() {
        let values = if df {
            let g = if l == 0 {
                previous.clone().expect("a frame before")
            } else {
                reference(&out[l - 1], l)
            };
            g.iter().zip(sent).map(|(g, d)| g + delta * d).collect()
        } else {
            sent.iter()
                .scan(0, |acc, d| {
                    *acc += delta * d;
                    Some(*acc)
                })
                .collect()
        };
        out.push(values);
    }
    out
}

#[cfg(test)]
mod tests {
    use chelys_core::__private::bitstream::BitWriter;

    use super::*;
    use crate::ps::bitstream::Envelope;
    use crate::raw_data_block::fill::SbrFill;
    use crate::sbr::bitstream::write_extension_data;

    /// A header whose every field differs from its default, and the first
    /// stop frequency down from 13 that gives valid tables at 48 kHz.
    fn header() -> Header {
        let bands = (0..=13)
            .rev()
            .map(|stop_freq| BandParameters {
                start_freq: 7,
                stop_freq,
                freq_scale: 1,
                alter_scale: false,
                xover_band: 1,
                noise_bands: 3,
            })
            .find(|&b| BandTables::new(48_000, b).is_ok_and(|t| t.n_q() >= 2))
            .expect("valid tables");
        let mut header = Header::new(bands, true);
        header.limiter_bands = 1;
        header.smoothing_mode = false;
        header
    }

    /// A channel's data of `grid` for the tables of `bands`, of values
    /// within the tables, varied by `seed`.
    fn channel(
        grid: &Grid,
        bands: &BandTables,
        seed: i32,
        balance: bool,
        invf: bool,
    ) -> ChannelData {
        let le = grid.envelopes();
        let lq = grid.noise_floors();
        let df_env: Vec<bool> = (0..le).map(|l| (l as i32 + seed) % 2 == 0).collect();
        let df_noise: Vec<bool> = (0..lq).map(|l| (l as i32 + seed) % 3 == 0).collect();
        let envelopes = (0..le)
            .map(|l| {
                let n = bands.envelope(grid.freq_res(l)).len() - 1;
                (0..n)
                    .map(|k| {
                        let v = (k as i32 * 7 + seed + l as i32) % 9 - 4;
                        if !df_env[l] && k == 0 {
                            v.abs() + if balance { 3 } else { 20 }
                        } else {
                            v
                        }
                    })
                    .collect()
            })
            .collect();
        let noise = (0..lq)
            .map(|l| {
                (0..bands.n_q())
                    .map(|k| {
                        let v = (k as i32 * 5 + seed) % 7 - 3;
                        if !df_noise[l] && k == 0 {
                            v.abs() + 4
                        } else {
                            v
                        }
                    })
                    .collect()
            })
            .collect();
        ChannelData {
            df_env,
            df_noise,
            invf: if invf {
                (0..bands.n_q())
                    .map(|b| ((b as i32 + seed) % 4) as u8)
                    .collect()
            } else {
                Vec::new()
            },
            envelopes,
            noise,
            add_harmonic: (seed % 2 == 1)
                .then(|| (0..bands.n_high()).map(|k| k % 3 == 0).collect()),
        }
    }

    fn grids() -> Vec<Grid> {
        vec![
            Grid::FixFix {
                envelopes: 1,
                freq_res: true,
            },
            Grid::FixFix {
                envelopes: 4,
                freq_res: false,
            },
            Grid::FixVar {
                var_bord: 3,
                rel: vec![2, 6, 4],
                pointer: 3,
                freq_res: vec![true, false, false, true],
            },
            Grid::VarFix {
                var_bord: 1,
                rel: vec![8],
                pointer: 1,
                freq_res: vec![false, true],
            },
            Grid::VarVar {
                var_bord_0: 2,
                var_bord_1: 1,
                rel_0: vec![2, 2],
                rel_1: vec![4, 4],
                pointer: 5,
                freq_res: vec![true, false, true, false, true],
            },
        ]
    }

    /// What the encoder writes, the reader reads back, at any bit of a
    /// block, with or without a header.
    /// No parametric stereo; a hold; a `ps_data()` with a header, of
    /// envelopes in frequency and in time; and one of more than 15 bytes,
    /// whose extension's size is escaped.
    fn ps_cases() -> Vec<Option<PsData>> {
        let coarse = Config {
            iid_mode: 0,
            icc_mode: 1,
        };
        let fine = Config {
            iid_mode: 4,
            icc_mode: 0,
        };
        let iid: Vec<i32> = (0..10).map(|b| b % 15 - 7).collect();
        let icc: Vec<i32> = (0..20).map(|b| b % 8).collect();
        let small = PsData {
            config: coarse,
            header: true,
            iid: vec![
                Envelope::of(&iid, None, false),
                Envelope::of(&iid, Some(&[0; 10]), true),
            ],
            icc: vec![
                Envelope::of(&icc, None, false),
                Envelope::of(&icc, Some(&[7; 20]), true),
            ],
        };
        let wide: Vec<i32> = (0..20).map(|b| if b % 2 == 0 { -15 } else { 15 }).collect();
        let large = PsData {
            config: fine,
            header: false,
            iid: vec![Envelope::of(&wide, None, false); 4],
            icc: vec![Envelope::of(&icc[..10], None, false); 4],
        };
        assert!(small.is_valid() && large.is_valid());
        assert!(large.bits() > 8 * 15);
        vec![None, Some(PsData::hold(coarse)), Some(small), Some(large)]
    }

    #[test]
    fn payloads_read_back() {
        let header = header();
        let bands = BandTables::new(48_000, header.bands).unwrap();
        let mut cases = Vec::new();
        for (i, grid) in grids().into_iter().enumerate() {
            let i = i as i32;
            cases.push((
                false,
                ElementData::Single(grid.clone(), channel(&grid, &bands, i, false, true)),
            ));
            cases.push((
                true,
                ElementData::Coupled(
                    grid.clone(),
                    [
                        channel(&grid, &bands, i, false, true),
                        channel(&grid, &bands, i + 1, true, false),
                    ],
                ),
            ));
            // The other channel's grid agrees with this one's on
            // bs_amp_res, as the encoder's do under a header of 3.0 dB
            // steps (see `ElementData::amp_res`).
            let other = if grid.forces_fine_steps() {
                Grid::FixFix {
                    envelopes: 1,
                    freq_res: false,
                }
            } else {
                grids()[(i as usize) % 4 + 1].clone()
            };
            cases.push((
                true,
                ElementData::Independent(
                    [grid.clone(), other.clone()],
                    [
                        channel(&grid, &bands, i, false, true),
                        channel(&other, &bands, i + 2, false, true),
                    ],
                ),
            ));
        }
        // Grids that disagree, under a header of 1.5 dB steps, where every
        // reading gives both channels 1.5 dB.
        let fine = Header {
            amp_res: false,
            ..header
        };
        let [one, four] = [&grids()[0], &grids()[1]];
        let mixed = ElementData::Independent(
            [one.clone(), four.clone()],
            [
                channel(one, &bands, 7, false, true),
                channel(four, &bands, 8, false, true),
            ],
        );
        for (pair, data, header) in (cases.into_iter())
            .map(|(pair, data)| (pair, data, header))
            .chain([(true, mixed, fine)])
        {
            assert!(data.fits(&bands));
            assert!(data.amp_res_is_unambiguous(header.amp_res));
            let ps_cases = if pair { vec![None] } else { ps_cases() };
            for (send, ps) in [false, true]
                .into_iter()
                .flat_map(|send| ps_cases.iter().map(move |ps| (send, ps.as_ref())))
            {
                let mut w = BitWriter::new();
                write_extension_data(&mut w, send.then_some(&header), header.amp_res, &data, ps)
                    .unwrap();
                let len = w.bit_len();
                let fill = SbrFill::new(w.into_bytes(), len);
                for offset in [0, 3] {
                    let mut w = BitWriter::new();
                    w.write(0, offset);
                    fill.write(&mut w);
                    assert_eq!(w.bit_len(), offset as usize + fill.bits() as usize);
                    let bytes = w.into_bytes();
                    let mut r = BitReader::new(&bytes);
                    r.read(offset);
                    assert_eq!(r.read(3), 6, "ID_FIL");
                    let mut cnt = r.read(4) as usize;
                    if cnt == 15 {
                        cnt += r.read(8) as usize - 1;
                    }
                    let payload: Vec<u8> = (0..cnt).map(|_| r.read(8) as u8).collect();
                    let previous = ps.map(|ps| ps.config);
                    let (read, current, _) = extension_payload_with_ps(
                        &payload,
                        cnt,
                        pair,
                        48_000,
                        Some(&header),
                        previous,
                    );
                    assert_eq!(read.header, send.then_some(header));
                    assert_eq!(current, header);
                    assert_eq!(read.data, data);
                    assert_eq!(read.ps.as_ref(), ps);
                }
            }
        }
    }
}

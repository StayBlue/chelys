// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The tables of parametric stereo in Subpart 8 of ISO/IEC 14496-3, as
//! printed: its Huffman tables (Annex 8.B, Tables 8.B.17 to 8.B.19), its
//! configurations and quantization grids (8.5.2, Tables 8.24 to 8.29), the
//! prototype filters of the hybrid filterbank of 10 and 20 stereo bands
//! (8.6.5.3, Table 8.37), and the encoder's stereo bands (8.C.6.2, Table
//! 8.C.2).
//!
//! Each row of a Huffman table is `(index, codeword)`, the codeword in
//! binary as printed; that the rows run in order of index, from the
//! table's least, is checked at compile time. Only the tables of what
//! chelys sends are given: none of IPD or OPD (Tables 8.B.20 and 8.B.21).

use crate::sbr::tables::{Codeword, HuffmanTable};

/// The rows as codewords, checking that they run in order of index from
/// `-N / 2` and that each codeword is of 1 to 20 binary digits.
const fn codewords<const N: usize>(rows: [(i32, &str); N]) -> [Codeword; N] {
    let mut out = [Codeword { bits: 0, len: 0 }; N];
    let mut i = 0;
    while i < N {
        let (index, digits) = rows[i];
        assert!(index == i as i32 - (N as i32) / 2, "rows out of order");
        let digits = digits.as_bytes();
        assert!(
            !digits.is_empty() && digits.len() <= 20,
            "a codeword's length"
        );
        let mut bits = 0;
        let mut j = 0;
        while j < digits.len() {
            assert!(digits[j] == b'0' || digits[j] == b'1', "a binary digit");
            bits = (bits << 1) | (digits[j] - b'0') as u32;
            j += 1;
        }
        out[i] = Codeword {
            bits,
            len: digits.len() as u32,
        };
        i += 1;
    }
    out
}

/// Table 8.B.17, `huff_iid_df[1]`.
pub const IID_DF_FINE: HuffmanTable = HuffmanTable {
    lav: 30,
    codewords: &IID_DF_FINE_CODEWORDS,
};

const IID_DF_FINE_CODEWORDS: [Codeword; 61] = codewords([
    (-30, "011111111010110100"),
    (-29, "011111111010110101"),
    (-28, "011111110101110110"),
    (-27, "011111110101110111"),
    (-26, "011111110101110100"),
    (-25, "011111110101110101"),
    (-24, "011111111010001010"),
    (-23, "011111111010001011"),
    (-22, "011111111010001000"),
    (-21, "01111111010000000"),
    (-20, "011111111010110110"),
    (-19, "01111111010000010"),
    (-18, "01111111010111000"),
    (-17, "0111111101000010"),
    (-16, "0111111110101110"),
    (-15, "011111110101111"),
    (-14, "01111111010001"),
    (-13, "01111111101001"),
    (-12, "0111111101001"),
    (-11, "011111101010"),
    (-10, "011111111011"),
    (-9, "01111111011"),
    (-8, "0111111011"),
    (-7, "0111111111"),
    (-6, "01111100"),
    (-5, "0111100"),
    (-4, "011100"),
    (-3, "01100"),
    (-2, "0000"),
    (-1, "001"),
    (0, "1"),
    (1, "010"),
    (2, "0001"),
    (3, "01101"),
    (4, "011101"),
    (5, "0111101"),
    (6, "01111101"),
    (7, "011111100"),
    (8, "0111111100"),
    (9, "01111111100"),
    (10, "01111110100"),
    (11, "011111101011"),
    (12, "0111111101010"),
    (13, "01111111101010"),
    (14, "01111111010110"),
    (15, "011111111010000"),
    (16, "0111111110101111"),
    (17, "0111111101000011"),
    (18, "01111111010111001"),
    (19, "01111111010000011"),
    (20, "011111111010110111"),
    (21, "01111111010000001"),
    (22, "011111111010001001"),
    (23, "011111111010001110"),
    (24, "011111111010001111"),
    (25, "011111111010001100"),
    (26, "011111111010001101"),
    (27, "011111111010110010"),
    (28, "011111111010110011"),
    (29, "011111111010110000"),
    (30, "011111111010110001"),
]);

/// Table 8.B.17, `huff_iid_dt[1]`.
pub const IID_DT_FINE: HuffmanTable = HuffmanTable {
    lav: 30,
    codewords: &IID_DT_FINE_CODEWORDS,
};

const IID_DT_FINE_CODEWORDS: [Codeword; 61] = codewords([
    (-30, "0100111011010100"),
    (-29, "0100111011010101"),
    (-28, "0100111011001110"),
    (-27, "0100111011001111"),
    (-26, "0100111011001100"),
    (-25, "0100111011010110"),
    (-24, "0100111011011000"),
    (-23, "0100111101000110"),
    (-22, "0100111101100000"),
    (-21, "010011100011000"),
    (-20, "010011100011001"),
    (-19, "010011101100100"),
    (-18, "010011101100101"),
    (-17, "010011101101101"),
    (-16, "010011110110001"),
    (-15, "01001110110111"),
    (-14, "01001111010110"),
    (-13, "0100111000111"),
    (-12, "0100111101001"),
    (-11, "0100111101101"),
    (-10, "010011101110"),
    (-9, "010011110111"),
    (-8, "01001111000"),
    (-7, "0100111001"),
    (-6, "010011010"),
    (-5, "010011111"),
    (-4, "0100000"),
    (-3, "010001"),
    (-2, "01010"),
    (-1, "011"),
    (0, "1"),
    (1, "00"),
    (2, "01011"),
    (3, "010010"),
    (4, "0100001"),
    (5, "01001100"),
    (6, "010011011"),
    (7, "0100111010"),
    (8, "01001111001"),
    (9, "01001110000"),
    (10, "010011101111"),
    (11, "010011100010"),
    (12, "0100111101010"),
    (13, "0100111011000"),
    (14, "01001111010111"),
    (15, "01001111010000"),
    (16, "010011110110010"),
    (17, "010011110100010"),
    (18, "010011100011010"),
    (19, "010011100011011"),
    (20, "0100111101100110"),
    (21, "0100111101100111"),
    (22, "0100111101100001"),
    (23, "0100111101000111"),
    (24, "0100111011011001"),
    (25, "0100111011010111"),
    (26, "0100111011001101"),
    (27, "0100111011010010"),
    (28, "0100111011010011"),
    (29, "0100111011010000"),
    (30, "0100111011010001"),
]);

/// Table 8.B.18, `huff_iid_df[0]`.
pub const IID_DF: HuffmanTable = HuffmanTable {
    lav: 14,
    codewords: &IID_DF_CODEWORDS,
};

const IID_DF_CODEWORDS: [Codeword; 29] = codewords([
    (-14, "11111111111111011"),
    (-13, "11111111111111100"),
    (-12, "11111111111111101"),
    (-11, "11111111111111010"),
    (-10, "1111111111111100"),
    (-9, "111111111111100"),
    (-8, "1111111111101"),
    (-7, "1111111110"),
    (-6, "111111110"),
    (-5, "1111110"),
    (-4, "111100"),
    (-3, "11101"),
    (-2, "1101"),
    (-1, "101"),
    (0, "0"),
    (1, "100"),
    (2, "1100"),
    (3, "11100"),
    (4, "111101"),
    (5, "111110"),
    (6, "11111110"),
    (7, "11111111110"),
    (8, "1111111111100"),
    (9, "11111111111100"),
    (10, "11111111111101"),
    (11, "111111111111101"),
    (12, "11111111111111110"),
    (13, "111111111111111110"),
    (14, "111111111111111111"),
]);

/// Table 8.B.18, `huff_iid_dt[0]`.
pub const IID_DT: HuffmanTable = HuffmanTable {
    lav: 14,
    codewords: &IID_DT_CODEWORDS,
};

const IID_DT_CODEWORDS: [Codeword; 29] = codewords([
    (-14, "1111111111111111001"),
    (-13, "1111111111111111010"),
    (-12, "1111111111111111011"),
    (-11, "11111111111111111000"),
    (-10, "11111111111111111001"),
    (-9, "11111111111111111010"),
    (-8, "11111111111111101"),
    (-7, "111111111111110"),
    (-6, "111111111110"),
    (-5, "1111111110"),
    (-4, "11111110"),
    (-3, "111110"),
    (-2, "1110"),
    (-1, "10"),
    (0, "0"),
    (1, "110"),
    (2, "11110"),
    (3, "1111110"),
    (4, "111111110"),
    (5, "11111111110"),
    (6, "1111111111110"),
    (7, "11111111111110"),
    (8, "11111111111111100"),
    (9, "1111111111111111000"),
    (10, "11111111111111111011"),
    (11, "11111111111111111100"),
    (12, "11111111111111111101"),
    (13, "11111111111111111110"),
    (14, "11111111111111111111"),
]);

/// Table 8.B.19, `huff_icc_df`.
pub const ICC_DF: HuffmanTable = HuffmanTable {
    lav: 7,
    codewords: &ICC_DF_CODEWORDS,
};

const ICC_DF_CODEWORDS: [Codeword; 15] = codewords([
    (-7, "11111111111111"),
    (-6, "11111111111110"),
    (-5, "111111111110"),
    (-4, "1111111110"),
    (-3, "1111110"),
    (-2, "11110"),
    (-1, "110"),
    (0, "0"),
    (1, "10"),
    (2, "1110"),
    (3, "111110"),
    (4, "11111110"),
    (5, "111111110"),
    (6, "11111111110"),
    (7, "1111111111110"),
]);

/// Table 8.B.19, `huff_icc_dt`.
pub const ICC_DT: HuffmanTable = HuffmanTable {
    lav: 7,
    codewords: &ICC_DT_CODEWORDS,
};

const ICC_DT_CODEWORDS: [Codeword; 15] = codewords([
    (-7, "11111111111110"),
    (-6, "1111111111110"),
    (-5, "11111111110"),
    (-4, "111111110"),
    (-3, "1111110"),
    (-2, "11110"),
    (-1, "110"),
    (0, "0"),
    (1, "10"),
    (2, "1110"),
    (3, "111110"),
    (4, "11111110"),
    (5, "1111111110"),
    (6, "111111111110"),
    (7, "11111111111111"),
]);

/// The stereo bands of each `iid_mode` (Table 8.24), `nr_iid_par_tab`;
/// `None` where it is reserved.
pub const NR_IID_PAR: [Option<usize>; 8] = [
    Some(10),
    Some(20),
    Some(34),
    Some(10),
    Some(20),
    Some(34),
    None,
    None,
];

/// The stereo bands of each `icc_mode` (Table 8.27), `nr_icc_par_tab`;
/// `None` where it is reserved. Modes 0 to 2 mix by procedure Ra, 3 to 5
/// by Rb.
pub const NR_ICC_PAR: [Option<usize>; 8] = NR_IID_PAR;

/// The IID of each index of the default quantization grid, from -7, in dB
/// (Table 8.25).
pub const IID_GRID: [f64; 15] = [
    -25.0, -18.0, -14.0, -10.0, -7.0, -4.0, -2.0, 0.0, 2.0, 4.0, 7.0, 10.0, 14.0, 18.0, 25.0,
];

/// The IID of each index of the fine quantization grid, from -15, in dB
/// (Table 8.26).
pub const IID_GRID_FINE: [f64; 31] = [
    -50.0, -45.0, -40.0, -35.0, -30.0, -25.0, -22.0, -19.0, -16.0, -13.0, -10.0, -8.0, -6.0, -4.0,
    -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 19.0, 22.0, 25.0, 30.0, 35.0, 40.0, 45.0,
    50.0,
];

/// The ICC of each index, from 0 (Table 8.28).
pub const ICC_GRID: [f64; 8] = [1.0, 0.937, 0.84118, 0.60092, 0.36764, 0.0, -0.589, -1.0];

/// `num_env_tab[frame_class][num_env_idx]` (Table 8.29).
#[cfg(any(test, feature = "unstable"))]
pub const NUM_ENV: [[usize; 4]; 2] = [[0, 1, 2, 4], [1, 2, 3, 4]];

/// The prototype filter `g0[n]` that splits QMF subband 0 into 8 (Table
/// 8.37).
pub const G0: [f64; 13] = [
    0.00746082949812,
    0.02270420949825,
    0.04546865930473,
    0.07266113929591,
    0.09885108575264,
    0.11793710567217,
    0.125,
    0.11793710567217,
    0.09885108575264,
    0.07266113929591,
    0.04546865930473,
    0.02270420949825,
    0.00746082949812,
];

/// The prototype filter `g1,2[n]` that splits QMF subbands 1 and 2 into 2
/// each (Table 8.37).
pub const G1: [f64; 13] = [
    0.0,
    0.01899487526049,
    0.0,
    -0.07293139167538,
    0.0,
    0.30596630545168,
    0.5,
    0.30596630545168,
    0.0,
    -0.07293139167538,
    0.0,
    0.01899487526049,
    0.0,
];

/// The sub subbands of each of the 20 stereo bands, `k` from the first to
/// the last (Table 8.C.2).
pub const STEREO_BANDS_20: [(usize, usize); 20] = [
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 5),
    (6, 6),
    (7, 7),
    (8, 8),
    (9, 9),
    (10, 10),
    (11, 11),
    (12, 12),
    (13, 13),
    (14, 14),
    (15, 15),
    (16, 17),
    (18, 20),
    (21, 24),
    (25, 29),
    (30, 41),
    (42, 70),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Each table is a code no codeword of which starts another, and
    /// whose codewords fill the code space (their Kraft sum is 1).
    #[test]
    fn the_huffman_tables_are_complete_prefix_codes() {
        for table in [IID_DF_FINE, IID_DT_FINE, IID_DF, IID_DT, ICC_DF, ICC_DT] {
            let words = table.codewords;
            let kraft: f64 = words.iter().map(|c| 0.5f64.powi(c.len as i32)).sum();
            assert_eq!(kraft, 1.0);
            for (i, a) in words.iter().enumerate() {
                for (j, b) in words.iter().enumerate() {
                    let prefix = b.len >= a.len && b.bits >> (b.len - a.len) == a.bits;
                    assert!(i == j || !prefix, "{a:?} starts {b:?}");
                }
            }
        }
    }

    /// The stereo bands run on from one another, over sub subbands 2 to
    /// 70, as Table 8.48 maps them to the 20 stereo bands.
    #[test]
    fn the_stereo_bands_cover_the_sub_subbands_from_2() {
        let mut next = 2;
        for &(first, last) in &STEREO_BANDS_20 {
            assert_eq!(first, next);
            assert!(last >= first);
            next = last + 1;
        }
        assert_eq!(next, 71);
    }

    #[test]
    fn the_prototype_filters_are_symmetric() {
        for g in [G0, G1] {
            for n in 0..13 {
                assert_eq!(g[n], g[12 - n]);
            }
        }
    }
}

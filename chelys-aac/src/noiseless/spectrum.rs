// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The `spectral_data()` of a section (Table 20): its lines as n-tuples of
//! the section's codebook, from the lowest line up, each codeword followed
//! by the sign bits of an unsigned codebook and, in `ESC_HCB`, by the
//! escape sequences of its lines (clause 9.3).

use chelys_core::__private::bitstream::BitWriter;

use super::codebooks::{
    CLASSES, ESC_FLAG, PAIR_BITS, PAIR_REACH, QUADRUPLE_BITS, QUADRUPLE_REACH, SpectrumCodebook,
    TupleBits, escape_bits, escape_sequence,
};

/// The bits of lines in each codebook, by its number, and 0 in those below
/// the first that codes them. Those of a window's 1024 lines stay below
/// 2^16: each takes at most 9 bits of a codeword of at most 16 (Table 20)
/// with its sign bits, and an escape sequence of at most 21.
pub(crate) type BookBits = [u16; 12];

/// The bits of `lines` in the codebooks of each of [`CLASSES`] from `class`
/// up, as [`write`] writes them. `class` is that of the lines' largest
/// magnitude, the first whose codebooks code them, and the lines divide
/// into quadruples.
pub(crate) fn bits_by_codebook(lines: &[i32], class: usize) -> BookBits {
    let mut bits = [0; 12];
    if class == 0 {
        // Lines of zeros, all one tuple.
        let (quadruples, pairs) = ((lines.len() / 4) as u16, (lines.len() / 2) as u16);
        let quadruple = QUADRUPLE_BITS[QUADRUPLE_BITS.len() / 2];
        let pair = PAIR_BITS[PAIR_BITS.len() / 2];
        bits[1..5].copy_from_slice(&quadruple.map(|bits| bits * quadruples));
        bits[5..].copy_from_slice(&pair.map(|bits| bits * pairs));
        return bits;
    }
    if class <= 2 {
        bits[1..5].copy_from_slice(&quadruples(lines));
    }
    bits[5..].copy_from_slice(&pairs(lines, class));
    bits
}

/// The least of `bits`, of lines of `class`, among the codebooks that code
/// them.
pub(crate) fn least(bits: &BookBits, class: usize) -> u32 {
    let first = CLASSES[class][0].index();
    (bits[first..].iter().copied().min()).map_or(0, u32::from)
}

/// The bits of `lines`, none of them beyond [`QUADRUPLE_REACH`], in the
/// codebooks 1 to 4.
fn quadruples(lines: &[i32]) -> TupleBits<4> {
    let mut bits = [0; 4];
    for tuple in lines.chunks_exact(4) {
        add(&mut bits, &QUADRUPLE_BITS[index::<QUADRUPLE_REACH>(tuple)]);
    }
    bits
}

/// The bits of `lines`, of `class`, in the codebooks 5 to 11.
fn pairs(lines: &[i32], class: usize) -> TupleBits<7> {
    let mut bits = [0; 7];
    if class < CLASSES.len() - 1 {
        for pair in lines.chunks_exact(2) {
            add(&mut bits, &PAIR_BITS[index::<PAIR_REACH>(pair)]);
        }
        return bits;
    }
    let reach = PAIR_REACH as i32;
    for pair in lines.chunks_exact(2) {
        let sent = [pair[0].clamp(-reach, reach), pair[1].clamp(-reach, reach)];
        add(&mut bits, &PAIR_BITS[index::<PAIR_REACH>(&sent)]);
        for line in pair {
            if line.unsigned_abs() >= ESC_FLAG {
                bits[6] += escape_bits(line.unsigned_abs()) as u16;
            }
        }
    }
    bits
}

/// The place of `tuple` in a table of `bits_by_tuple` of `REACH`.
fn index<const REACH: usize>(tuple: &[i32]) -> usize {
    tuple.iter().fold(0, |index, &line| {
        index * (2 * REACH + 1) + line.wrapping_add(REACH as i32) as usize
    })
}

fn add<const BOOKS: usize>(sum: &mut TupleBits<BOOKS>, bits: &TupleBits<BOOKS>) {
    for (sum, bits) in sum.iter_mut().zip(bits) {
        *sum += bits;
    }
}

/// The fewest bits that `lines`, a scalefactor band's quantized lines, take
/// in `spectral_data()` in the codebooks of the first of [`CLASSES`] that
/// codes them, or `None` if a line's magnitude exceeds what any codes.
pub fn least_bits(lines: &[i32]) -> Option<u32> {
    let largest = lines
        .iter()
        .map(|line| line.unsigned_abs())
        .max()
        .unwrap_or(0);
    let of = |bits: &[u16]| bits.iter().copied().min().map_or(0, u32::from);
    Some(match super::codebooks::class(largest)? {
        0 => 0,
        class @ 1..=2 => of(&quadruples(lines)[2 * (class - 1)..2 * class]),
        class @ 3..=5 => of(&pairs(lines, class)[2 * (class - 3)..2 * (class - 2)]),
        class => of(&pairs(lines, class)[6..]),
    })
}

/// Writes `lines` in `codebook`: for each n-tuple its codeword, then, in an
/// unsigned codebook, a sign bit for each nonzero line, '1' for a negative
/// one, then, in `ESC_HCB`, the escape sequence of each line of
/// [`ESC_FLAG`] or more, lower lines first in each.
///
/// # Panics
///
/// If a line is one the codebook cannot code, or the lines do not divide
/// into its n-tuples: a caller's error.
pub(super) fn write(codebook: &SpectrumCodebook, lines: &[i32], w: &mut BitWriter) {
    let dimension = codebook.dimension();
    assert!(
        lines.len() % dimension == 0,
        "{} lines do not divide into tuples of {dimension}",
        lines.len()
    );
    let largest = codebook.largest_magnitude();
    for tuple in lines.chunks_exact(dimension) {
        assert!(
            tuple.iter().all(|line| line.unsigned_abs() <= largest),
            "codebook {} cannot code {tuple:?}",
            codebook.number()
        );
        let codeword = codebook.codeword(codebook.index(tuple));
        w.write(codeword.bits, codeword.len);
        if codebook.is_unsigned() {
            for &line in tuple.iter().filter(|&&line| line != 0) {
                w.write_bool(line < 0);
            }
        }
        if codebook.has_escapes() {
            for line in tuple {
                let magnitude = line.unsigned_abs();
                if magnitude >= ESC_FLAG {
                    let escape = escape_sequence(magnitude);
                    w.write(escape.bits, escape.len);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use chelys_core::__private::bitstream::BitWriter;

    use super::super::codebooks::{Codebook, MAX_MAGNITUDE, class};
    use super::super::decoder::{BitReader, Noise, spectral_data};
    use super::*;

    /// Lines that codebook `number` codes, drawn from its whole range.
    fn lines_for(noise: &mut Noise, number: u8, len: usize) -> Vec<i32> {
        let largest = Codebook::new(number).unwrap().largest_magnitude();
        (0..len)
            .map(|_| {
                // In ESC_HCB, mostly lines below the escapes.
                let reach = if largest == MAX_MAGNITUDE && noise.below(4) > 0 {
                    17
                } else {
                    largest
                };
                let magnitude = noise.below(reach + 1) as i32;
                if noise.below(2) == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect()
    }

    /// The bits of `lines` written in codebook `number`, checking that they
    /// decode as written.
    fn written_bits(number: u8, lines: &[i32]) -> u32 {
        let book = Codebook::new(number).unwrap().spectrum().unwrap();
        let mut w = BitWriter::new();
        write(book, lines, &mut w);
        let bits = w.bit_len() as u32;
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        let offsets = [0, lines.len() as u16];
        let decoded = spectral_data(&mut r, &[(number, 0, 1)], &offsets, lines.len());
        assert_eq!(decoded, lines, "codebook {number}");
        assert_eq!(r.position() as u32, bits);
        bits
    }

    #[test]
    fn lines_are_counted_in_every_codebook_that_codes_them_as_written() {
        let mut noise = Noise::new(1);
        for number in 0..=11 {
            for _ in 0..50 {
                let len = 4 * (1 + noise.below(24) as usize);
                let lines = if number == 0 {
                    vec![0; len]
                } else {
                    lines_for(&mut noise, number, len)
                };
                let largest = lines.iter().map(|line| line.unsigned_abs()).max().unwrap();
                let class = class(largest).unwrap();
                let counted = bits_by_codebook(&lines, class);
                for (other, &counted) in (0..).zip(&counted) {
                    let codebook = Codebook::new(other).unwrap();
                    let codes = CLASSES[class..].iter().any(|c| c.contains(&codebook));
                    let expected = match codebook.spectrum() {
                        Some(_) if codes => written_bits(other, &lines),
                        _ => continue,
                    };
                    assert_eq!(
                        u32::from(counted),
                        expected,
                        "{lines:?} in codebook {other}"
                    );
                }
                let first = CLASSES[class][0].index();
                let all = counted[first..].iter().copied().min().unwrap();
                assert_eq!(least(&counted, class), u32::from(all));
                let own = CLASSES[class].iter().map(|book| counted[book.index()]);
                assert_eq!(least_bits(&lines), own.min().map(u32::from));
            }
        }
    }

    #[test]
    fn escapes_reach_the_largest_magnitude() {
        let lines = [8191, -8191, 16, -15, 0, 31, -32, 4095];
        let book = Codebook::ESC.spectrum().unwrap();
        // The codewords, 7 sign bits, and escapes of 21, 21, 5, 5, 7 and 19
        // bits.
        let codewords: u32 = (lines.chunks(2))
            .map(|pair| book.codeword(book.index(pair)).len)
            .sum();
        let bits = codewords + 7 + 21 + 21 + 5 + 5 + 7 + 19;
        assert_eq!(written_bits(11, &lines), bits);
        assert_eq!(u32::from(bits_by_codebook(&lines, 6)[11]), bits);
    }

    #[test]
    #[should_panic(expected = "cannot code")]
    fn a_line_beyond_the_codebook_is_refused() {
        let book = Codebook::new(5).unwrap().spectrum().unwrap();
        write(book, &[5, 0], &mut BitWriter::new());
    }

    #[test]
    #[should_panic(expected = "cannot code")]
    fn a_line_beyond_the_escapes_is_refused() {
        write(
            Codebook::ESC.spectrum().unwrap(),
            &[MAX_MAGNITUDE as i32 + 1, 0],
            &mut BitWriter::new(),
        );
    }
}

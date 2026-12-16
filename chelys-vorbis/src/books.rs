// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The codeword lengths of the residues' and floors' codebooks, fitted to
//! what chelys's encoder codes at the rate of the stream.
//!
//! The specification describes no encoder, and its codebooks are chelys's
//! own. A stream's setup header carries one set of them, and what they are
//! to code follows its noise offset: so there is a [set](SETS) for each of
//! a few ranges of offsets, for the residue of a coupled pair and for that
//! of channels coded each on its own.
//!
//! Each book's lengths are those of a Huffman code for how often its
//! entries were coded in chelys's own streams, of the 51 tracks of the
//! tuning set of chelys's corpus (see `chelys_core::quality`) at 44.1 kHz,
//! in stereo or mixed to mono, at the set's offsets. As each partition of a
//! residue takes the class that codes it in the fewest bits (see
//! [`residue`](super::residue)), the entries coded follow the lengths, and
//! are counted again with the books fitted to them, until neither changes.
//! `training` does so, and writes `books/tables.rs`.
//!
//! A set's counts take in a share of those of the sets of higher offsets,
//! whose values are smaller. Fitted to music at their own offsets alone,
//! the sets of low offsets gave the small values that it seldom has there
//! long codewords, and content that has many, as tones and channels of
//! opposite signs have, took up to 17% more bytes than with one set of
//! books; with the share, the tones and chirps tried took 1.6% more at
//! most, and fewer on average.
//!
//! The lengths follow the encoder: they are to be made again as it changes
//! what it codes.

#[rustfmt::skip]
mod tables;

/// Each codebook's codeword lengths, in the setup header's order: each
/// entry's, or 0 where it is left unused.
pub type Lengths = &'static [&'static [u8]];

/// A range of noise offsets whose streams take the same books.
pub struct Set {
    /// The highest offset of the range, in dB, which starts above that of
    /// the set before.
    pub up_to_db: f64,
    /// The offsets of the streams that the books are fitted to.
    #[cfg_attr(not(test), allow(dead_code))]
    pub offsets_db: &'static [f64],
}

/// The sets, by rising offsets. With the books of either set beside it, the
/// tuning set took as many bytes at -12.8, -6.7, -1.5 and 2.4 dB in stereo,
/// and at -12.0, -6.0, -2.4 and 1.2 in mono: the ranges of both end between
/// the two, and at most about 0.3% is lost in either.
///
/// The offsets that a set is fitted to matter beyond its own range: the
/// last set's moved from 1.9 to 2.1 dB, the training came to rest on books
/// for the middle set in mono that took up to 0.4% more.
pub const SETS: [Set; 5] = [
    Set::new(-12.4, &[-20.0, -14.0]),
    Set::new(-6.6, &[-10.4, -8.9]),
    Set::new(-2.0, &[-6.5, -4.8, -3.4]),
    Set::new(1.9, &[-1.0]),
    Set::new(f64::INFINITY, &[1.9, 8.0]),
];

impl Set {
    const fn new(up_to_db: f64, offsets_db: &'static [f64]) -> Self {
        Self {
            up_to_db,
            offsets_db,
        }
    }
}

/// The lengths of the books of a stream of `channels` channels coded at
/// `noise_offset_db`, or about it.
pub fn lengths(channels: usize, noise_offset_db: f64) -> Lengths {
    let set = (SETS.iter().position(|set| noise_offset_db <= set.up_to_db))
        .expect("the last set has no highest offset");
    if channels == 2 {
        tables::COUPLED[set]
    } else {
        tables::UNCOUPLED[set]
    }
}

/// `lengths` as a [`Codebook`](super::codebook::Codebook) takes them.
pub fn used(lengths: &[u8]) -> Vec<Option<u8>> {
    (lengths.iter())
        .map(|&length| (length > 0).then_some(length))
        .collect()
}

/// The lengths of a set's floors' books alone.
#[cfg(test)]
pub fn floor_lengths() -> Lengths {
    let lengths = lengths(1, 0.0);
    &lengths[lengths.len() - super::floor::entries().len()..]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::floor;
    use crate::residue::ResidueKind;
    use crate::setup::Setup;

    #[test]
    fn each_set_has_a_length_for_each_entry_that_its_books_code() {
        for (kind, sets) in [
            (ResidueKind::Uncoupled, tables::UNCOUPLED),
            (ResidueKind::Coupled, tables::COUPLED),
        ] {
            let mut entries = kind.entries();
            entries.extend(floor::entries().map(|entries| vec![true; entries]));
            for lengths in sets {
                let coded: Vec<Vec<bool>> = (lengths.iter())
                    .map(|book| book.iter().map(|&length| length > 0).collect())
                    .collect();
                assert_eq!(coded, entries);
            }
        }
    }

    /// [`Codebook`](crate::codebook::Codebook) checks that each book's
    /// lengths make a full tree.
    #[test]
    fn each_set_makes_a_setup() {
        for lengths in tables::UNCOUPLED {
            Setup::with_lengths(1, lengths);
        }
        for lengths in tables::COUPLED {
            Setup::with_lengths(2, lengths);
        }
    }

    #[test]
    fn each_set_is_fitted_to_offsets_within_its_range() {
        let mut above = f64::NEG_INFINITY;
        for set in &SETS {
            for &offset in set.offsets_db {
                assert!(above <= offset && offset <= set.up_to_db, "{offset} dB");
            }
            above = set.up_to_db;
        }
    }

    #[test]
    fn a_stream_takes_the_set_of_its_offset() {
        assert_eq!(lengths(2, -30.0), tables::COUPLED[0]);
        assert_eq!(lengths(2, SETS[1].up_to_db), tables::COUPLED[1]);
        assert_eq!(lengths(1, SETS[1].up_to_db + 0.1), tables::UNCOUPLED[2]);
        assert_eq!(lengths(6, 1e9), tables::UNCOUPLED[4]);
        for pair in SETS.windows(2) {
            assert!(pair[0].up_to_db < pair[1].up_to_db);
        }
    }
}

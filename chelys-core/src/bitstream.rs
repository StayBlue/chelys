// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! Most-significant-bit-first bit output, as used by the `bslbf` and `uimsbf`
//! mnemonics (clause 2.2.6 of ISO/IEC 11172-3, clause 4.6 of ISO/IEC
//! 13818-7).

#[derive(Debug, Default)]
pub struct BitWriter {
    /// The bits written, but for those of `held`: whole words of 32 bits.
    bytes: Vec<u8>,
    /// The bits not yet in `bytes`, the last written lowest, below others
    /// that are.
    held: u64,
    /// How many they are, fewer than 32.
    held_len: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Writes `value` in `bits` bits, most significant first.
    ///
    /// # Panics
    ///
    /// If `bits` is above 32, or, in builds with debug assertions, if
    /// `value` does not fit in `bits` bits: a caller's error, of which
    /// other builds write the low `bits` bits.
    #[inline]
    pub fn write(&mut self, value: u32, bits: u32) {
        assert!(bits <= 32, "cannot write {bits} bits at once");
        debug_assert!(
            bits == 32 || value >> bits == 0,
            "value {value} does not fit in {bits} bits"
        );
        self.held = (self.held << bits) | (u64::from(value) & ((1 << bits) - 1));
        self.held_len += bits;
        if self.held_len >= 32 {
            self.held_len -= 32;
            let word = (self.held >> self.held_len) as u32;
            self.bytes.extend_from_slice(&word.to_be_bytes());
        }
    }

    #[inline]
    pub fn write_bool(&mut self, flag: bool) {
        self.write(u32::from(flag), 1);
    }

    pub fn bit_len(&self) -> usize {
        8 * self.bytes.len() + self.held_len as usize
    }

    /// Returns the written bytes; a trailing partial byte is zero-filled.
    pub fn into_bytes(mut self) -> Vec<u8> {
        let last = ((self.held << (32 - self.held_len)) as u32).to_be_bytes();
        let len = self.held_len.div_ceil(8) as usize;
        self.bytes.extend_from_slice(&last[..len]);
        self.bytes
    }
}

/// The bytes as binary digits, most significant first, for tests to compare
/// written bits with the fields they spell.
pub fn binary_digits(bytes: &[u8]) -> String {
    bytes
        .iter()
        .flat_map(|byte| {
            (0..8)
                .rev()
                .map(move |i| if (byte >> i) & 1 == 1 { '1' } else { '0' })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_msb_first_across_byte_boundaries() {
        let mut w = BitWriter::new();
        w.write(0b101, 3);
        w.write(0b1_1110_0001, 9);
        w.write_bool(true);
        assert_eq!(w.bit_len(), 13);
        assert_eq!(w.into_bytes(), [0b1011_1110, 0b0001_1000]);
    }

    #[test]
    fn writes_full_words() {
        let mut w = BitWriter::new();
        w.write(0xDEAD_BEEF, 32);
        assert_eq!(w.into_bytes(), [0xDE, 0xAD, 0xBE, 0xEF]);
    }

    /// Fields of every width, from every place in a word.
    #[test]
    fn packs_fields_of_every_width_at_every_offset() {
        for offset in 0..32 {
            let mut w = BitWriter::new();
            w.write(0, offset);
            let mut expected = "0".repeat(offset as usize);
            for bits in (0..=32).chain((0..=32).rev()) {
                let value = (0xB5A6_39C7u64 & ((1 << bits) - 1)) as u32;
                w.write(value, bits);
                if bits > 0 {
                    expected += &format!("{value:0width$b}", width = bits as usize);
                }
                assert_eq!(w.bit_len(), expected.len());
            }
            expected += &"0".repeat(expected.len().next_multiple_of(8) - expected.len());
            assert_eq!(binary_digits(&w.into_bytes()), expected, "offset {offset}");
        }
    }

    #[test]
    fn zero_width_write_is_a_no_op() {
        let mut w = BitWriter::new();
        w.write(0, 0);
        assert_eq!(w.bit_len(), 0);
        assert!(w.into_bytes().is_empty());
    }
}

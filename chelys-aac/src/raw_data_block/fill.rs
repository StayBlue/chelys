// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The `fill_element()` (Table 26), with an `extension_payload()` (Table
//! 28) of fill data: what pads a frame to the length the bitrate needs
//! once the bit reservoir is full (clauses 8.8.2.2 and C.7.3).

use chelys_core::__private::bitstream::BitWriter;

use super::ID_FIL;

/// The bits of a `fill_element()` before its payload, with its
/// `id_syn_ele`: `id_syn_ele` and `count`.
const FILL_HEADER_BITS: usize = 3 + 4;

/// The most bytes of `extension_payload()` one `fill_element()` is given:
/// as many as `count` gives without `esc_count`.
///
/// Spec reading: the standard gives two lengths for a `count` of 15. Table
/// 26 reads `cnt = count; if (cnt == 15) cnt += esc_count - 1;`, and
/// `extension_payload(cnt)` (Table 28) is then `cnt` bytes, its
/// `extension_type` and `fill_nibble` among them; but clause 8.7.2 says
/// that `count` "is incremented with the value of esc_count if count
/// equals 15", one more, and that "the resulting number gives the number
/// of fill_bytes to be read". The escape is not used: each `fill_element()` holds at
/// most 14 bytes, which both readings give the same length, and more
/// elements fill more.
const MAX_FILL_BYTES: usize = 14;

/// `extension_type` (Table 40).
///
/// Spec reading: of the two types for filling, `EXT_FILL` leaves its bits
/// undefined (it falls to the `other_bits` of Table 28), and
/// `EXT_FILL_DATA` defines them, as a pattern for receivers that recover
/// their clock from the stream (clause 8.8.2.2); that one is taken.
const EXT_FILL_DATA: u32 = 0b0001;

/// `fill_nibble` and `fill_byte`: "normatively defined" (clause 8.8.2.2).
const FILL_NIBBLE: u32 = 0b0000;
const FILL_BYTE: u32 = 0b1010_0101;

/// Writes as many `fill_element()`s, each with its `id_syn_ele`, as fill
/// `bits` to within the 7 bits that byte alignment pads: none if `bits` is
/// below 8. Gives the bits written.
///
/// A `fill_element()` takes 7 bits and from 0 to 14 bytes after them, so
/// one of them reaches each length of 7 bits more than a byte multiple up
/// to its longest, and more take each a part. Fill elements may come
/// anywhere in a `raw_data_block()`, any number of them (clause 8.2.1.1).
pub fn write_fill(w: &mut BitWriter, bits: usize) -> usize {
    let mut left = bits;
    while left >= 8 {
        let cnt = ((left - FILL_HEADER_BITS) / 8).min(MAX_FILL_BYTES);
        w.write(ID_FIL, 3);
        w.write(cnt as u32, 4); // count, below 15: no esc_count
        // extension_payload(cnt), cnt bytes, while cnt > 0.
        if cnt > 0 {
            w.write(EXT_FILL_DATA, 4); // extension_type
            w.write(FILL_NIBBLE, 4);
            for _ in 0..cnt - 1 {
                w.write(FILL_BYTE, 8);
            }
        }
        left -= FILL_HEADER_BITS + 8 * cnt;
    }
    bits - left
}

/// `extension_type` `EXT_SBR_DATA` (ISO/IEC 14496-3, Table 4.127).
const EXT_SBR_DATA: u32 = 0b1101;

/// The most bytes of `extension_payload()` a `fill_element()` holds: a
/// `count` of 15 and an `esc_count` of 255, read as Table 26 reads them.
const MAX_ESCAPED_BYTES: usize = 15 + 255 - 1;

/// A `fill_element()` of its own for the `sbr_extension_data()` of the
/// audio channel element before it (ISO/IEC 14496-3, 4.5.2.8.2.2): an
/// `extension_payload()` of `EXT_SBR_DATA`, which "shall not contain any
/// other extension_payload" (4.5.2.1.5.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SbrFill {
    /// The bits of `sbr_extension_data()` up to its `bs_fill_bits`, the
    /// last byte's unused bits zero.
    bytes: Vec<u8>,
    len: usize,
}

impl SbrFill {
    /// The most bits the element takes, with its `id_syn_ele`: one
    /// `fill_element()` holds the whole payload (4.5.2.1.5.2), of at most
    /// [`MAX_ESCAPED_BYTES`].
    pub const MAX_BITS: u32 = (FILL_HEADER_BITS + 8 + 8 * MAX_ESCAPED_BYTES) as u32;

    /// The fill element of the `len` bits of `sbr_extension_data()` in
    /// `bytes`, up to its `bs_fill_bits`.
    ///
    /// # Panics
    ///
    /// If the payload is longer than a fill element holds (see
    /// [`Self::bits_of`]): a caller's error.
    pub fn new(bytes: Vec<u8>, len: usize) -> Self {
        assert_eq!(bytes.len(), len.div_ceil(8), "{len} bits");
        assert!(Self::bits_of(len).is_some(), "{len} bits of SBR data");
        Self { bytes, len }
    }

    /// The bits of the element of `len` bits of `sbr_extension_data()`,
    /// with its `id_syn_ele`, at most [`Self::MAX_BITS`]; or none where
    /// they are more than one fill element holds.
    pub fn bits_of(len: usize) -> Option<u32> {
        let cnt = cnt(len);
        let esc_count = if cnt >= 15 { 8 } else { 0 };
        (cnt <= MAX_ESCAPED_BYTES).then_some((FILL_HEADER_BITS + esc_count + 8 * cnt) as u32)
    }

    /// The bits of the element, with its `id_syn_ele`.
    pub fn bits(&self) -> u32 {
        Self::bits_of(self.len).expect("a payload a fill element holds")
    }

    /// Writes the element, with its `id_syn_ele`.
    ///
    /// Spec reading: of the two lengths that the standard gives for a
    /// `count` of 15 (see [`MAX_FILL_BYTES`]), the payload, which here
    /// cannot be split between elements, takes Table 26's, which Table
    /// 4.13 of ISO/IEC 14496-3 repeats: `cnt = 15 + esc_count - 1`, rather
    /// than its clause 4.5.2.1.5.3's `15 + esc_count`.
    ///
    /// Settled by decoding with ffmpeg and FAAD2 (black box): both decode
    /// streams whose payloads take `esc_count` without complaint, and the
    /// band SBR reconstructs from them at the original's energies;
    /// `ffmpeg_and_faad_read_the_escaped_length_of_sbr_payloads` in
    /// `chelys-conformance`'s `aac_sbr`.
    pub fn write(&self, w: &mut BitWriter) {
        let cnt = cnt(self.len);
        w.write(ID_FIL, 3);
        if cnt >= 15 {
            w.write(15, 4);
            w.write((cnt - 14) as u32, 8);
        } else {
            w.write(cnt as u32, 4);
        }
        w.write(EXT_SBR_DATA, 4);
        let whole = self.len / 8;
        for &byte in &self.bytes[..whole] {
            w.write(u32::from(byte), 8);
        }
        let rest = (self.len % 8) as u32;
        if rest > 0 {
            w.write(u32::from(self.bytes[whole] >> (8 - rest)), rest);
        }
        // bs_fill_bits, to the payload's last byte.
        let align = (8 * cnt - 4 - self.len) as u32;
        w.write(0, align);
    }
}

/// `cnt` of a payload of `len` bits of `sbr_extension_data()`: the bytes
/// of the `extension_payload()`, its `extension_type` and the
/// `bs_fill_bits` that align it among them, as `sbr_extension_data()`
/// returns them (Table 4.67).
fn cnt(len: usize) -> usize {
    (4 + len).div_ceil(8)
}

#[cfg(test)]
mod tests {
    use chelys_core::__private::bitstream::binary_digits;

    use super::*;

    #[test]
    fn an_sbr_payload_fills_its_bytes() {
        let fill = |len: usize| {
            // len bits of ones.
            let mut bytes = vec![0xFF; len.div_ceil(8)];
            if len % 8 != 0 {
                bytes[len / 8] = 0xFF << (8 - len % 8);
            }
            let fill = SbrFill::new(bytes, len);
            let mut w = BitWriter::new();
            fill.write(&mut w);
            assert_eq!(w.bit_len() as u32, fill.bits());
            binary_digits(&w.into_bytes())[..fill.bits() as usize].to_owned()
        };
        // 4 bits of extension_type and 3 of data: one byte, aligned by 1.
        assert_eq!(fill(3), ["110", "0001", "1101", "111", "0"].concat());
        // 14 bytes of payload: count 14.
        assert_eq!(&fill(108)[..11], ["110", "1110", "1101"].concat());
        // 15 bytes: count 15 and esc_count 1.
        let escaped = fill(109);
        assert_eq!(&escaped[..19], ["110", "1111", "00000001", "1101"].concat());
        assert_eq!(escaped.len(), 7 + 8 + 8 * 15);
        // The longest: count 15 and esc_count 255, 269 bytes.
        let longest = fill(8 * 269 - 4);
        assert_eq!(&longest[..15], ["110", "1111", "11111111"].concat());
        assert_eq!(longest.len() as u32, SbrFill::MAX_BITS);
        assert_eq!(SbrFill::bits_of(8 * 269 - 3), None);
    }

    fn filled(bits: usize) -> String {
        let mut w = BitWriter::new();
        let written = write_fill(&mut w, bits);
        assert_eq!(written, w.bit_len());
        assert!(bits - written < 8, "{bits} bits filled with {written}");
        binary_digits(&w.into_bytes())[..written].to_owned()
    }

    #[test]
    fn bits_that_alignment_pads_are_left() {
        assert_eq!(filled(7), "");
    }

    #[test]
    fn the_shortest_element_has_no_payload() {
        // id_syn_ele ID_FIL, count 0.
        assert_eq!(filled(8), ["110", "0000"].concat());
        assert_eq!(filled(14), ["110", "0000"].concat());
    }

    #[test]
    fn a_payload_is_fill_data() {
        // count 2: extension_type EXT_FILL_DATA, fill_nibble, a fill_byte.
        assert_eq!(
            filled(23),
            ["110", "0010", "0001", "0000", "10100101"].concat()
        );
    }

    #[test]
    fn the_longest_element_has_14_bytes_and_no_escape() {
        let longest = ["110", "1110", "0001", "0000", &"10100101".repeat(13)].concat();
        assert_eq!(filled(7 + 8 * 14), longest);
        // The next byte starts a second element.
        assert_eq!(filled(7 + 8 * 15), [&longest, "110", "0000"].concat());
    }

    #[test]
    fn every_length_is_reached_with_elements_enough() {
        for bits in 0..8 * 2000 {
            let fill = filled(bits);
            // No element's count is the escape, 15.
            assert!(!fill.contains("1101111"), "{bits}: {fill}");
        }
    }
}

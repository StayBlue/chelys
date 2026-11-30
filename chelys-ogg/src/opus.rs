// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! Ogg Opus streams (RFC 7845) of Opus packets that any encoder made, with
//! the stream's identification header as the encoder gave it.
//!
//! Clause references refer to RFC 7845, or where they name it, to RFC
//! 6716, Opus, for a packet's duration and framing, or to RFC 3533.
//!
//! A decoder's output is at 48 kHz, whatever the input's rate, and starts
//! with the stream's pre-skip, samples that precede the input; every
//! granule position counts samples at 48 kHz from the start of that output
//! (clause 4).

use std::fmt;

use crate::PageSink;
use crate::page::{Limits, MAX_SEGMENTS, NO_PACKET_ENDS, PAGE_BYTES, Pager};

/// The rate of a decoder's output, at which every granule position and
/// duration is counted (clause 4).
pub const SAMPLE_RATE: u32 = 48_000;

/// The longest packet, 120 ms: "the audio duration contained within a
/// packet MUST NOT exceed 120 ms" (RFC 6716, clause 3.2.5).
const MAX_PACKET_DURATION: u32 = 5760;

/// The bytes per Opus stream past which a demuxer "SHOULD treat audio data
/// packets as invalid" (clause 6).
const MAX_PACKET_BYTES_PER_STREAM: usize = 61_440;

/// The longest packet that completes on the page it begins on: 254
/// segments of 255 bytes and one of 254 (RFC 3533, clause 6).
const MAX_ONE_PAGE_PACKET: usize = (MAX_SEGMENTS - 1) * 255 + 254;

/// An Opus stream as its identification header, the "OpusHead" packet
/// (clause 5.1), describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    header: Vec<u8>,
    channels: u8,
    pre_skip: u16,
    stream_count: u8,
}

/// Why an identification header was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// A header that does not start with "OpusHead", or of a version whose
    /// upper four bits are not 0 (clause 5.1), or too short for its fields,
    /// or too long to complete on the first page, as it must (clause 3).
    Header,
    /// No channels, or more than the channel mapping family allows: 1 or 2
    /// of family 0, 1 to 8 of family 1 and 1 to 255 of family 255.
    Channels(u8),
    /// A channel mapping family that RFC 7845 does not define: 2 to 254.
    Family(u8),
    /// A channel mapping table that RFC 7845 forbids: no streams, more
    /// coupled streams than streams, more than 255 decoded channels, or a
    /// channel mapped to a decoded channel that does not exist.
    Mapping,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Header => write!(f, "not an Ogg Opus identification header"),
            Self::Channels(channels) => write!(
                f,
                "{channels} channels, which the channel mapping family does not allow"
            ),
            Self::Family(family) => write!(
                f,
                "channel mapping family {family}, which RFC 7845 does not define"
            ),
            Self::Mapping => write!(f, "a channel mapping table that RFC 7845 forbids"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    /// The configuration of a stream whose identification header, the
    /// "OpusHead" packet of an Ogg Opus stream (clause 5.1), is `header`.
    ///
    /// The header is written as it is given, once checked. A header of any
    /// version up to 15 is taken, as clause 5.1 asks of a reader, and any
    /// bytes after its channel mapping are kept. The reserved channel
    /// mapping families 2 to 254 (clause 5.1.1.4) are refused.
    ///
    /// # Errors
    ///
    /// [`ConfigError`] if `header` is not an identification header of a
    /// version this one is compatible with, or gives channels or a mapping
    /// that RFC 7845 does not allow, or is longer than a page can hold
    /// whole, 65,024 bytes.
    //
    // Spec reading: the header is written as it is given, once checked,
    // rather than written anew from its fields, so that the stream holds
    // the header its encoder made. Its version "MUST always be '1'", but
    // a reader "SHOULD accept any stream with a version number of '15' or
    // less", and "MUST NOT treat it as invalid for containing additional
    // data" after the fields where the version is later: a header of a
    // version up to 15 is taken, with any bytes after the channel mapping,
    // which are kept, as they may be fields of a later minor version.
    //
    // Spec reading: the families 2 to 254 are reserved (clause 5.1.1.4),
    // and are refused, though "A demuxer implementation encountering a
    // reserved 'channel mapping family' value SHOULD act as though the
    // value is 255". A writer that read such a header's table as family
    // 255's could misread a family defined since, whose table differs, and
    // so the number of streams that the packets' sizes are bounded by (see
    // `Writer::push`).
    pub fn from_id_header(header: &[u8]) -> Result<Self, ConfigError> {
        let fixed = header.get(..19).ok_or(ConfigError::Header)?;
        // "It is placed alone (without any other packet data) on the first
        // page of the logical Ogg bitstream and completes on that page"
        // (clause 3).
        if &fixed[..8] != b"OpusHead" || fixed[8] > 15 || header.len() > MAX_ONE_PAGE_PACKET {
            return Err(ConfigError::Header);
        }
        let channels = fixed[9];
        let pre_skip = u16::from_le_bytes([fixed[10], fixed[11]]);
        let stream_count = match fixed[18] {
            0 if (1..=2).contains(&channels) => 1,
            0 => return Err(ConfigError::Channels(channels)),
            family => {
                let allowed = match family {
                    1 => 8,
                    255 => 255,
                    family => return Err(ConfigError::Family(family)),
                };
                let table = header.get(19..21 + usize::from(channels));
                let table = table.ok_or(ConfigError::Header)?;
                if !(1..=allowed).contains(&channels) {
                    return Err(ConfigError::Channels(channels));
                }
                // "This value MUST NOT be zero", "This MUST be no larger
                // than the total number of streams", "(M + N), MUST be no
                // larger than 255", and each index "MUST either be smaller
                // than (M + N) or be the special value 255" (clause 5.1.1).
                let (n, m) = (u32::from(table[0]), u32::from(table[1]));
                let decoded = n + m;
                let indices = (table[2..].iter()).all(|&i| u32::from(i) < decoded || i == 255);
                if n == 0 || m > n || decoded > 255 || !indices {
                    return Err(ConfigError::Mapping);
                }
                table[0]
            }
        };
        Ok(Self {
            header: header.to_vec(),
            channels,
            pre_skip,
            stream_count,
        })
    }

    /// The number of output channels.
    pub fn channels(&self) -> u8 {
        self.channels
    }

    /// The samples at 48 kHz that a decoder's output starts with before
    /// the input.
    pub fn pre_skip(&self) -> u16 {
        self.pre_skip
    }

    /// The number of Opus streams that each packet holds: 1 of channel
    /// mapping family 0, and otherwise as the channel mapping table gives.
    pub fn stream_count(&self) -> u8 {
        self.stream_count
    }

    /// The identification header, as given.
    pub fn id_header(&self) -> &[u8] {
        &self.header
    }
}

/// Why a packet was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PacketError {
    /// An empty packet: an Opus packet "MUST contain at least one byte"
    /// (RFC 6716, clause 3.1, \[R1\]), and a demuxer "MUST treat a
    /// zero-octet audio data packet as if it were a malformed Opus packet"
    /// (clause 3).
    Empty,
    /// A packet whose first Opus packet is of code 3 without a frame count,
    /// or with a count of 0 or more than 120 ms of audio, which RFC 6716
    /// forbids (clause 3.2.5, \[R5\]).
    FrameCount,
    /// A packet of more than 61,440 bytes per Opus stream, which a demuxer
    /// "SHOULD treat ... as invalid" (clause 6).
    TooLarge { size: usize, limit: usize },
}

impl fmt::Display for PacketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "an empty Opus packet"),
            Self::FrameCount => write!(f, "an Opus packet without a valid frame count"),
            Self::TooLarge { size, limit } => write!(
                f,
                "an Opus packet of {size} bytes, larger than the {limit} of its streams"
            ),
        }
    }
}

impl std::error::Error for PacketError {}

/// Why a stream could not end as asked. Nothing was written: the pages
/// written before are not yet a whole stream, which the writer, given back
/// with the error (see [`Unfinished`]), can still end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FinishError {
    /// No audio packet was given: a stream has at least one.
    NoPackets,
    /// The packets decode to fewer samples than the pre-skip: they end
    /// before the input would start, which makes a stream that a demuxer
    /// "MUST treat ... as invalid" (clause 4.5).
    ShorterThanPreSkip { samples: u64, pre_skip: u64 },
    /// The length given is not one the packets present: it ends past them,
    /// or not past the start of the last packet, which would then give no
    /// sample.
    Length {
        /// The samples of each channel given.
        length: u64,
        /// The samples of each channel the packets decode to after the
        /// pre-skip, the padding included.
        samples: u64,
    },
}

impl fmt::Display for FinishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoPackets => write!(f, "an Ogg Opus stream of no audio packets"),
            Self::ShorterThanPreSkip { samples, pre_skip } => write!(
                f,
                "packets of {samples} samples of each channel, which end before the pre-skip of {pre_skip}"
            ),
            Self::Length { length, samples } => write!(
                f,
                "an input of {length} samples of each channel, which packets of {samples} after the pre-skip cannot end with"
            ),
        }
    }
}

impl std::error::Error for FinishError {}

/// A [`Writer`] that [`finish`](Writer::finish) could not end, given back
/// as it was before the call, with why: nothing was written, and it can be
/// ended again, with another length, or given further packets.
pub struct Unfinished {
    // Boxed, as the writer is large for the `Err` of a `Result`.
    writer: Box<Writer>,
    error: FinishError,
}

impl Unfinished {
    /// Why the stream could not end.
    pub fn error(&self) -> FinishError {
        self.error
    }

    /// The writer, as it was before the call.
    pub fn into_writer(self) -> Writer {
        *self.writer
    }
}

impl fmt::Debug for Unfinished {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Unfinished")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for Unfinished {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for Unfinished {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

/// Writes Opus packets that any encoder made as an Ogg stream of one
/// logical stream, written as the packets come: its
/// [`header_pages`](Self::header_pages), then pages of audio, which a
/// [`PageSink`] takes, so that the stream can be sent or played as it is
/// written.
///
/// The pages are laid out as clauses 3 and 4 ask: the identification
/// header alone on the first page, marked as the beginning of the stream,
/// of granule position 0; the comment header, which the writer makes, from
/// the second page on, ending the page it completes on, of granule position
/// 0, and any page before that it spans of -1; then the audio packets, the
/// first on a fresh page, each page of the granule position of the samples
/// that the packets completed on it and before decode to, the pre-skip
/// included, or -1 where none completes; and the last page marked as the
/// end of the stream, of the granule position of the input's end (see
/// [`finish`](Self::finish)). A packet that does not fit on a page
/// continues on the next.
///
/// The stream starts at granule position 0, with the encoder's first
/// packet: it is not cropped, it has no gaps to repair, and it is not
/// multiplexed with other logical streams. Streams of different serial
/// numbers can be chained, one written after another (RFC 3533, clause 4).
///
/// The comment header gives the vendor string given and no comments, as
/// tags are left to other tools.
///
/// ```
/// use chelys_ogg::opus::{Config, Writer};
///
/// // Mono, of a pre-skip of 312 samples, as an encoder would give it.
/// let mut id_header = b"OpusHead".to_vec();
/// id_header.extend_from_slice(&[1, 1, 0x38, 0x01, 0x80, 0xbb, 0, 0, 0, 0, 0]);
/// let config = Config::from_id_header(&id_header)?;
/// let mut writer = Writer::new(config, "an encoder", 0x6368_656c);
/// let mut ogg = writer.header_pages().to_vec();
/// // Two packets of 20 ms of CELT, 960 samples each.
/// writer.push(&[0xf8, 0xff, 0xfe], &mut ogg)?;
/// writer.push(&[0xf8, 0xff, 0xfe], &mut ogg)?;
/// writer.finish(Some(1000), &mut ogg)?;
/// assert_eq!(&ogg[28..36], b"OpusHead");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Writer {
    pager: Pager,
    header_pages: Vec<u8>,
    pre_skip: u64,
    max_packet: usize,
    /// The latest packet, which is held until the next comes, or the
    /// stream ends and gives the page it completes on its granule position.
    held: Vec<u8>,
    /// The duration of the packet held, if one is.
    held_duration: Option<u32>,
    /// The samples that the packets taken decode to, the one held included.
    samples: u64,
}

impl Writer {
    /// A writer of the stream that `config` describes, into a logical
    /// stream of serial number `serial_number`, whose comment header gives
    /// `vendor` as its vendor string, as clause 5.2 has it identify "the
    /// codec encoder and encapsulation implementations".
    ///
    /// A page of audio takes further packets until it holds 4096 bytes, or
    /// its packets span a second, 48,000 granule positions, which count
    /// samples at 48 kHz whatever the input's sample rate (clause 4).
    ///
    /// Each logical stream of a physical stream is to have a serial number
    /// of its own (RFC 3533, clause 4): give one that no other stream of the
    /// same physical stream has, or, without knowing theirs, draw it at
    /// random. The same packets and serial number give the same stream.
    ///
    /// # Panics
    ///
    /// If `vendor` reaches 4 GiB, which its length, of 32 bits, cannot
    /// give.
    //
    // Spec reading: RFC 3533 says a logical stream's serial number "is
    // created randomly" (clause 4), and requires only that each logical
    // stream of a physical stream has its own. It is taken from the
    // caller, who knows what else the physical stream holds, such as
    // streams chained before or after this one, so that the same packets
    // give the same stream; a caller that does not know may draw it at
    // random.
    pub fn new(config: Config, vendor: &str, serial_number: u32) -> Self {
        let limits = Limits {
            bytes: PAGE_BYTES,
            span: u64::from(SAMPLE_RATE),
            segments: MAX_SEGMENTS,
        };
        Self::with_limits(config, vendor, serial_number, limits)
    }

    /// As [`new`](Self::new), with the pages ended at `limits`.
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), and if the identification header does not
    /// fit on one page of `limits`.
    pub(crate) fn with_limits(
        config: Config,
        vendor: &str,
        serial_number: u32,
        limits: Limits,
    ) -> Self {
        let id_header = config.id_header();
        assert!(
            id_header.len() / 255 < limits.segments,
            "the identification header does not fit on one page"
        );
        let mut pager = Pager::new(serial_number, limits, NO_PACKET_ENDS);
        let mut header_pages = Vec::new();
        pager.packet(id_header, 0, &mut header_pages);
        pager.flush(&mut header_pages);
        // Spec reading: "the comment header packet MUST finish the page on
        // which it completes", whose granule position "MUST be zero"
        // (clauses 3 and 4); clause 4 gives no other page of the comment
        // header a granule position, but "A page that is entirely spanned
        // by a single packet (that completes on a subsequent page) has no
        // granule position, and the granule position field is set to the
        // special value '-1'", as RFC 3533 has it of any page on which no
        // packet ends (clause 6). The pages that the comment header spans
        // before the one it completes on are of -1, unlike the header pages
        // of Vorbis, which Appendix A.2 of its specification gives 0.
        //
        // Settled by decoding with ffmpeg (black box): it decodes a stream
        // whose comment header spans pages of granule position -1, and
        // whose audio packets continue across pages, to the samples of the
        // Ogg Opus file of the same packets; the conformance test is
        // `ffmpeg_decodes_headers_and_packets_continued_across_pages`.
        pager.packet(&comment_header(vendor), 0, &mut header_pages);
        pager.flush(&mut header_pages);
        Self {
            pager,
            header_pages,
            pre_skip: u64::from(config.pre_skip),
            max_packet: MAX_PACKET_BYTES_PER_STREAM * usize::from(config.stream_count),
            held: Vec::new(),
            held_duration: None,
            samples: 0,
        }
    }

    /// The pages of the two headers, which begin the stream, before any
    /// page that [`push`](Self::push) or [`finish`](Self::finish) gives.
    /// They are fixed when the writer is made.
    pub fn header_pages(&self) -> &[u8] {
        &self.header_pages
    }

    /// The samples at 48 kHz of each channel that the packets taken decode
    /// to, the pre-skip and any padding included.
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Takes the next packet, an Ogg packet of Opus: one Opus packet of
    /// each of the streams of the stream's channel mapping, as clause 3
    /// frames them. Its duration is read from its first Opus packet's TOC
    /// byte, and frame count if it has one (RFC 6716, clause 3). `out` is
    /// given the pages that the packet before it completes: each packet is
    /// held until the next comes, as only the last page may end within its
    /// last packet, which [`finish`](Self::finish) writes.
    ///
    /// The Opus packets of an Ogg packet of several streams are to last as
    /// long as each other, as "All of the Opus packets in a single Ogg
    /// packet MUST be constrained to have the same duration" (clause 3): the
    /// caller is to give such packets only, as an encoder makes them. The
    /// writer does not check it.
    ///
    /// Packets of more than 61,440 bytes per Opus stream, which clause 6
    /// says a demuxer "SHOULD" treat as invalid, are refused.
    ///
    /// # Errors
    ///
    /// [`PacketError`] if the packet is empty, of more than 61,440 bytes
    /// per stream, or its first Opus packet's frame count is not one RFC
    /// 6716 allows. The rest of the packet is not checked against the other
    /// requirements of RFC 6716, clause 3.4. The packet is not taken, and
    /// `out` is given nothing.
    //
    // Spec reading: clause 3 also says that "An implementation of this
    // specification SHOULD treat any Opus packet whose duration is
    // different from that of the first Opus packet in an Ogg packet as if
    // it were a malformed Opus packet". The writer departs from it: it
    // reads the duration of the first Opus packet alone, and does not walk
    // the others, in the self-delimiting framing of RFC 6716's Appendix B
    // but the last, to compare theirs. It does not decode, and reads of a
    // packet only what the mapping requires, its granule positions; a
    // packet whose streams differ is written as it is given.
    //
    // Spec reading: packets of more than 61,440 bytes per Opus stream are
    // refused, the bound past which clause 6 has a demuxer "SHOULD treat
    // audio data packets as invalid ... unless they have a specific reason
    // for allowing extra padding". Clause 6 also lets a demuxer treat as
    // invalid any packet of more than 61,440 bytes in a stream of channel
    // mapping family 0 or 1, but only as it "MAY": a packet of several
    // streams may be larger, which a demuxer should take, and which the
    // writer takes.
    pub fn push<O: PageSink + ?Sized>(
        &mut self,
        packet: &[u8],
        out: &mut O,
    ) -> Result<(), PacketError> {
        if packet.is_empty() {
            return Err(PacketError::Empty);
        }
        if packet.len() > self.max_packet {
            return Err(PacketError::TooLarge {
                size: packet.len(),
                limit: self.max_packet,
            });
        }
        let duration = packet_duration(packet)?;
        if self.held_duration.is_some() {
            self.pager.packet(&self.held, self.samples, out);
        }
        self.held.clear();
        self.held.extend_from_slice(packet);
        self.held_duration = Some(duration);
        self.samples += u64::from(duration);
        Ok(())
    }

    /// Ends the stream: gives `out` the pages left, the last marked as the
    /// end of the stream, of the granule position of the input's end, which
    /// is `length` samples at 48 kHz after the pre-skip if given, and
    /// otherwise the end of every sample that the packets decode to.
    ///
    /// A `length` ends the stream within its last packet, whose samples
    /// past it a decoder discards (clause 4.4): an encoder's last packet
    /// holds the input's last sample and padding after it. "The number of
    /// discarded samples SHOULD be no larger than the number decoded from
    /// the last packet".
    ///
    /// The end is to be past the last packet's start, so that the last
    /// packet keeps at least one sample, of the input or of the pre-skip: a
    /// `length` of 0 is so taken where the last packet holds the pre-skip's
    /// last sample, and refused where the pre-skip is 0.
    ///
    /// # Errors
    ///
    /// [`Unfinished`], which gives the writer back as it was, if
    /// [`FinishError::NoPackets`]: no packet was taken;
    /// [`FinishError::ShorterThanPreSkip`]: the packets end before the
    /// pre-skip; or [`FinishError::Length`]: `length` ends past the
    /// packets, or not past the start of the last. `out` is then given
    /// nothing.
    pub fn finish<O: PageSink + ?Sized>(
        mut self,
        length: Option<u64>,
        out: &mut O,
    ) -> Result<(), Unfinished> {
        let end = match self.end(length) {
            Ok(end) => end,
            Err(error) => {
                return Err(Unfinished {
                    writer: Box::new(self),
                    error,
                });
            }
        };
        self.pager.packet(&self.held, end, out);
        self.pager.finish(out);
        Ok(())
    }

    /// The granule position of the stream's end, of the input's `length`
    /// if given, as [`finish`](Self::finish) gives the last page.
    fn end(&self, length: Option<u64>) -> Result<u64, FinishError> {
        let last = self.held_duration.ok_or(FinishError::NoPackets)?;
        let (samples, pre_skip) = (self.samples, self.pre_skip);
        if samples < pre_skip {
            return Err(FinishError::ShorterThanPreSkip { samples, pre_skip });
        }
        match length {
            None => Ok(samples),
            Some(length) => {
                // Spec reading: clause 4.4 would allow discarding all of the
                // last packet's samples, as "The number of discarded samples
                // SHOULD be no larger than the number decoded from the last
                // packet" admits as many as it decodes to. The writer refuses
                // it: a last packet of which no sample is kept lies wholly
                // past the input's end, and the end is to be past its start,
                // as `chelys-mp4` has it, so that the same packets and length
                // make an Ogg stream and an MP4 file alike, or neither.
                let last_start = samples - u64::from(last);
                match pre_skip.checked_add(length) {
                    Some(end) if last_start < end && end <= samples => Ok(end),
                    _ => Err(FinishError::Length {
                        length,
                        samples: samples - pre_skip,
                    }),
                }
            }
        }
    }
}

/// The comment header (clause 5.2): its magic signature, `vendor`, and a
/// user comment list of no comments, with no framing bit after it.
fn comment_header(vendor: &str) -> Vec<u8> {
    let len = u32::try_from(vendor.len()).expect("a vendor string of less than 4 GiB");
    let mut header = Vec::with_capacity(16 + vendor.len());
    header.extend_from_slice(b"OpusTags");
    header.extend_from_slice(&len.to_le_bytes());
    header.extend_from_slice(vendor.as_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header
}

/// The duration of a packet, in samples at 48 kHz: that of its first Opus
/// packet, which the others last as long as (clause 3).
///
/// A packet's frame size is its configuration's, in the top five bits of
/// its TOC byte (RFC 6716, clause 3.1, Table 2), and its number of frames
/// is coded in the two lowest bits: one, two, two, or for code 3, the low
/// six bits of the next byte, which "MUST NOT be zero" (clause 3.2.5). The
/// self-delimiting framing of the first packets of an Ogg packet of several
/// streams adds a length after these bytes, which so are read alike (RFC
/// 6716, Appendix B).
///
/// # Errors
///
/// [`PacketError::Empty`] if the packet is empty, and
/// [`PacketError::FrameCount`] if it is of code 3 without its frame count,
/// or with a frame count of 0 or more than 120 ms of audio ([R5]).
fn packet_duration(packet: &[u8]) -> Result<u32, PacketError> {
    let &toc = packet.first().ok_or(PacketError::Empty)?;
    let config = toc >> 3;
    let frame = match config {
        // SILK-only: 10, 20, 40 and 60 ms.
        0..=11 => [480, 960, 1920, 2880][usize::from(config % 4)],
        // Hybrid: 10 and 20 ms.
        12..=15 => [480, 960][usize::from(config % 2)],
        // CELT-only: 2.5, 5, 10 and 20 ms.
        _ => [120, 240, 480, 960][usize::from(config % 4)],
    };
    let frames = match toc & 0b11 {
        0 => 1,
        1 | 2 => 2,
        _ => u32::from(packet.get(1).ok_or(PacketError::FrameCount)? & 0x3f),
    };
    let duration = frame * frames;
    if !(1..=MAX_PACKET_DURATION).contains(&duration) {
        return Err(PacketError::FrameCount);
    }
    Ok(duration)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::tests::{packets, read};

    const BEGINNING_OF_STREAM: u8 = 0x02;
    const END_OF_STREAM: u8 = 0x04;

    /// An identification header of the fields given, without a channel
    /// mapping table.
    fn id_header(version: u8, channels: u8, pre_skip: u16, family: u8) -> Vec<u8> {
        let mut header = b"OpusHead".to_vec();
        header.extend_from_slice(&[version, channels]);
        header.extend_from_slice(&pre_skip.to_le_bytes());
        header.extend_from_slice(&44_100u32.to_le_bytes());
        header.extend_from_slice(&(-256i16).to_le_bytes());
        header.push(family);
        header
    }

    fn stereo(pre_skip: u16) -> Config {
        Config::from_id_header(&id_header(1, 2, pre_skip, 0)).unwrap()
    }

    /// A packet of 20 ms of CELT, 960 samples, of `len` bytes, each byte
    /// after the TOC byte `fill`.
    fn packet(len: usize, fill: u8) -> Vec<u8> {
        let mut packet = vec![fill; len];
        packet[0] = 31 << 3;
        packet
    }

    /// The stream of `packets`, in a writer made by `writer`.
    fn write(mut writer: Writer, packets: &[Vec<u8>], length: Option<u64>) -> Vec<u8> {
        let mut ogg = writer.header_pages().to_vec();
        for packet in packets {
            writer.push(packet, &mut ogg).unwrap();
        }
        writer.finish(length, &mut ogg).unwrap();
        ogg
    }

    #[test]
    fn the_stream_holds_the_headers_and_packets_as_rfc_7845_lays_them_out() {
        let header = id_header(1, 2, 312, 0);
        let config = Config::from_id_header(&header).unwrap();
        // Five seconds of packets of 20 ms, of sizes that vary.
        let audio: Vec<_> = (0..250).map(|i| packet(50 + i % 30, i as u8)).collect();
        let ogg = write(Writer::new(config, "chelys", 42), &audio, None);
        let pages = read(&ogg);
        // The identification header alone, as given.
        assert_eq!(pages[0].parts, [(header, true)]);
        assert_eq!(
            (pages[0].granule_position, pages[0].flags),
            (0, BEGINNING_OF_STREAM)
        );
        // The comment header alone, ending its page.
        let tags = [&b"OpusTags"[..], &[6, 0, 0, 0], b"chelys", &[0; 4]].concat();
        assert_eq!(pages[1].parts, [(tags, true)]);
        assert_eq!(pages[1].granule_position, 0);
        for (i, page) in pages.iter().enumerate() {
            assert_eq!(page.serial_number, 42);
            assert_eq!(page.sequence_number, i as u32);
            let flags = (if i == 0 { BEGINNING_OF_STREAM } else { 0 })
                | (if i == pages.len() - 1 {
                    END_OF_STREAM
                } else {
                    0
                });
            assert_eq!(page.flags, flags, "page {i}");
        }
        // The audio from a fresh page, each page of the samples of the
        // packets completed on it and before.
        let written: Vec<_> = packets(&pages[2..]).into_iter().map(|(d, _)| d).collect();
        assert_eq!(written, audio);
        let mut ended = 0;
        for page in &pages[2..] {
            ended += page.parts.iter().filter(|(_, ends)| *ends).count();
            assert_eq!(page.granule_position, 960 * ended as u64);
        }
        assert_eq!(pages.last().unwrap().granule_position, 250 * 960);
        // Pages of a second of packets, which is fewer bytes than 4096.
        assert_eq!(pages.len(), 2 + 5);
        assert!(pages[2..].iter().all(|p| p.parts.len() == 50));
    }

    #[test]
    fn a_page_of_audio_takes_no_packet_once_it_holds_4096_bytes() {
        let audio: Vec<_> = (0..100).map(|i| packet(1000, i as u8)).collect();
        let ogg = write(Writer::new(stereo(0), "", 1), &audio, None);
        let pages = read(&ogg);
        assert!(pages[2..].iter().all(|p| p.parts.len() <= 5));
        assert_eq!(pages[2].parts.len(), 5);
        assert_eq!(pages[2].granule_position, 5 * 960);
    }

    #[test]
    fn a_comment_header_that_spans_pages_leaves_them_of_no_granule_position() {
        let limits = Limits {
            bytes: 1,
            span: 1,
            segments: 2,
        };
        let vendor = "v".repeat(1100);
        let audio: Vec<_> = (0..4).map(|i| packet(600, i)).collect();
        let writer = Writer::with_limits(stereo(312), &vendor, 9, limits);
        let ogg = write(writer, &audio, None);
        let pages = read(&ogg);
        // 1116 bytes of comment header: four segments of 255 and one of 96,
        // on three pages, the first two of which it spans.
        assert_eq!(pages[0].parts.len(), 1);
        let positions: Vec<_> = pages[1..4].iter().map(|p| p.granule_position).collect();
        assert_eq!(positions, [NO_PACKET_ENDS, NO_PACKET_ENDS, 0]);
        let all = packets(&pages);
        assert_eq!(all[1].0, comment_header(&vendor));
        assert_eq!(all[1].1, 0);
        // The audio from a fresh page, each packet of three segments over
        // two pages.
        assert_eq!(pages[4].flags, 0);
        let audio_positions: Vec<_> = pages[4..].iter().map(|p| p.granule_position).collect();
        assert_eq!(
            audio_positions,
            [
                NO_PACKET_ENDS,
                960,
                NO_PACKET_ENDS,
                1920,
                NO_PACKET_ENDS,
                2880,
                NO_PACKET_ENDS,
                3840
            ]
        );
        let written: Vec<_> = all[2..].iter().map(|(d, _)| d.clone()).collect();
        assert_eq!(written, audio);
    }

    #[test]
    fn a_length_ends_the_last_page_within_the_last_packet() {
        let audio = vec![packet(10, 1); 3];
        let end = |pre_skip, length| {
            let mut writer = Writer::new(stereo(pre_skip), "", 1);
            let mut ogg = writer.header_pages().to_vec();
            for packet in &audio {
                writer.push(packet, &mut ogg).unwrap();
            }
            assert_eq!(writer.samples(), 2880);
            (writer.finish(length, &mut ogg).map_err(|e| e.error())).map(|()| {
                let pages = read(&ogg);
                let last = pages.last().unwrap();
                assert_eq!(last.flags, END_OF_STREAM);
                assert_eq!(last.parts.len(), 3);
                last.granule_position
            })
        };
        assert_eq!(end(312, None), Ok(2880));
        assert_eq!(end(312, Some(2568)), Ok(2880));
        assert_eq!(end(312, Some(1609)), Ok(1921));
        let error = |length| {
            Err(FinishError::Length {
                length,
                samples: 2568,
            })
        };
        assert_eq!(end(312, Some(1608)), error(1608));
        assert_eq!(end(312, Some(2569)), error(2569));
        assert_eq!(end(312, Some(u64::MAX)), error(u64::MAX));
        // No pre-skip: the end past the last packet's start.
        assert_eq!(end(0, Some(1921)), Ok(1921));
        assert_eq!(
            end(0, Some(1920)),
            Err(FinishError::Length {
                length: 1920,
                samples: 2880
            })
        );
        // A pre-skip that reaches into the last packet: an input of 0.
        assert_eq!(end(2000, Some(0)), Ok(2000));
        assert_eq!(end(2000, Some(880)), Ok(2880));
    }

    #[test]
    fn a_stream_of_one_packet_of_no_input_ends_within_the_pre_skip() {
        let mut writer = Writer::new(stereo(312), "", 1);
        let mut ogg = writer.header_pages().to_vec();
        writer.push(&packet(10, 0), &mut ogg).unwrap();
        writer.finish(Some(0), &mut ogg).unwrap();
        let pages = read(&ogg);
        assert_eq!(pages.len(), 3);
        assert_eq!(pages[2].granule_position, 312);
        // And with no pre-skip, a length of 0 leaves the packet nothing.
        let mut writer = Writer::new(stereo(0), "", 1);
        writer.push(&packet(10, 0), &mut Vec::new()).unwrap();
        assert_eq!(
            writer
                .finish(Some(0), &mut Vec::new())
                .map_err(|e| e.error()),
            Err(FinishError::Length {
                length: 0,
                samples: 960
            })
        );
    }

    #[test]
    fn streams_that_cannot_end_as_asked_are_refused_writing_nothing() {
        let writer = Writer::new(stereo(312), "", 1);
        let mut out = Vec::new();
        let refused = writer.finish(None, &mut out).unwrap_err();
        assert_eq!(refused.error(), FinishError::NoPackets);
        assert!(out.is_empty());
        // A packet of 2.5 ms, shorter than the pre-skip.
        let mut writer = Writer::new(stereo(312), "", 1);
        writer.push(&[16 << 3], &mut out).unwrap();
        assert_eq!(
            writer.finish(None, &mut out).map_err(|e| e.error()),
            Err(FinishError::ShorterThanPreSkip {
                samples: 120,
                pre_skip: 312
            })
        );
        assert!(out.is_empty());
    }

    #[test]
    fn a_refused_end_gives_the_writer_back_to_end_as_asked() {
        let audio: Vec<_> = (0..120).map(|i| packet(80 + i % 40, i as u8)).collect();
        let length = 120 * 960 - 312 - 500;
        let expected = write(Writer::new(stereo(312), "x", 5), &audio, Some(length));
        let mut writer = Writer::new(stereo(312), "x", 5);
        let mut ogg = writer.header_pages().to_vec();
        for packet in &audio {
            writer.push(packet, &mut ogg).unwrap();
        }
        // Past the packets, then before the last: refused, writing nothing.
        let written = ogg.len();
        for wrong in [length + 1000, length - 1000] {
            let refused = writer.finish(Some(wrong), &mut ogg).unwrap_err();
            assert_eq!(
                refused.error(),
                FinishError::Length {
                    length: wrong,
                    samples: 120 * 960 - 312
                }
            );
            assert_eq!(refused.to_string(), refused.error().to_string());
            assert_eq!(ogg.len(), written);
            writer = refused.into_writer();
        }
        writer.finish(Some(length), &mut ogg).unwrap();
        assert_eq!(ogg, expected);
        // A writer of no packets, given one after it was refused.
        let writer = Writer::new(stereo(312), "x", 5);
        let mut ogg = writer.header_pages().to_vec();
        let mut writer = writer.finish(None, &mut ogg).unwrap_err().into_writer();
        for packet in &audio {
            writer.push(packet, &mut ogg).unwrap();
        }
        writer.finish(Some(length), &mut ogg).unwrap();
        assert_eq!(ogg, expected);
    }

    #[test]
    fn packets_that_rfc_6716_or_7845_forbids_are_refused() {
        let mut writer = Writer::new(stereo(0), "", 1);
        let mut out = Vec::new();
        assert_eq!(writer.push(&[], &mut out), Err(PacketError::Empty));
        let refused: [&[u8]; 4] = [
            &[(31 << 3) | 3],
            &[(31 << 3) | 3, 0],
            &[(31 << 3) | 3, 0b1100_0000],
            &[(16 << 3) | 3, 49],
        ];
        for packet in refused {
            assert_eq!(
                writer.push(packet, &mut out),
                Err(PacketError::FrameCount),
                "{packet:?}"
            );
        }
        assert_eq!(
            writer.push(&packet(61_441, 0), &mut out),
            Err(PacketError::TooLarge {
                size: 61_441,
                limit: 61_440
            })
        );
        assert_eq!(writer.samples(), 0);
        writer.push(&packet(61_440, 0), &mut out).unwrap();
        writer.push(&[(3 << 3) | 3, 2], &mut out).unwrap();
        assert_eq!(writer.samples(), 960 + 5760);
        // Of four streams, four times as large.
        let mut header = id_header(1, 6, 312, 1);
        header.extend_from_slice(&[4, 2, 0, 4, 1, 2, 3, 5]);
        let config = Config::from_id_header(&header).unwrap();
        let mut writer = Writer::new(config, "", 1);
        writer.push(&packet(4 * 61_440, 0), &mut out).unwrap();
        assert_eq!(
            writer.push(&packet(4 * 61_440 + 1, 0), &mut out),
            Err(PacketError::TooLarge {
                size: 4 * 61_440 + 1,
                limit: 4 * 61_440
            })
        );
    }

    #[test]
    fn a_packet_lasts_its_first_opus_packets_frames() {
        // Each configuration, of one frame.
        let sizes = [
            480, 960, 1920, 2880, 480, 960, 1920, 2880, 480, 960, 1920, 2880, 480, 960, 480, 960,
            120, 240, 480, 960, 120, 240, 480, 960, 120, 240, 480, 960, 120, 240, 480, 960,
        ];
        for (config, size) in sizes.into_iter().enumerate() {
            let toc = (config as u8) << 3;
            assert_eq!(packet_duration(&[toc]), Ok(size), "{config}");
            assert_eq!(packet_duration(&[toc | 0b100]), Ok(size), "{config}");
            assert_eq!(packet_duration(&[toc | 1, 0, 0]), Ok(2 * size), "{config}");
            assert_eq!(packet_duration(&[toc | 2, 0]), Ok(2 * size), "{config}");
        }
        // Code 3: the frame count, its v and p bits aside.
        assert_eq!(packet_duration(&[(31 << 3) | 3, 0b1100_0011]), Ok(3 * 960));
        assert_eq!(packet_duration(&[(16 << 3) | 3, 48]), Ok(48 * 120));
        assert_eq!(packet_duration(&[(3 << 3) | 3, 2]), Ok(5760));
        assert_eq!(
            packet_duration(&[(3 << 3) | 3, 3]),
            Err(PacketError::FrameCount)
        );
        // The second stream's packet, self-delimited, is not read: the
        // first's length byte, then a packet of another duration.
        assert_eq!(packet_duration(&[31 << 3, 1, 0, 16 << 3]), Ok(960));
    }

    #[test]
    fn headers_and_mappings_that_rfc_7845_forbids_are_refused() {
        let refused = |header: &[u8], error| {
            assert_eq!(Config::from_id_header(header), Err(error), "{header:?}");
        };
        refused(b"OpusHead", ConfigError::Header);
        refused(&id_header(16, 2, 0, 0), ConfigError::Header);
        refused(&id_header(1, 3, 0, 0), ConfigError::Channels(3));
        refused(&id_header(1, 0, 0, 0), ConfigError::Channels(0));
        let mut not_opus = id_header(1, 2, 0, 0);
        not_opus[4] = b'T';
        refused(&not_opus, ConfigError::Header);
        // A family with no table, or a table cut short.
        refused(&id_header(1, 2, 0, 1), ConfigError::Header);
        refused(
            &[&id_header(1, 2, 0, 1)[..], &[1, 1, 0]].concat(),
            ConfigError::Header,
        );
        let mapping = |family, channels, table: &[u8]| {
            [&id_header(1, channels, 0, family)[..], table].concat()
        };
        refused(&mapping(2, 1, &[1, 0, 0]), ConfigError::Family(2));
        refused(&mapping(254, 1, &[1, 0, 0]), ConfigError::Family(254));
        refused(
            &mapping(1, 9, &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            ConfigError::Channels(9),
        );
        refused(&mapping(255, 0, &[1, 0]), ConfigError::Channels(0));
        refused(&mapping(1, 1, &[0, 0, 255]), ConfigError::Mapping);
        refused(&mapping(1, 1, &[1, 2, 0]), ConfigError::Mapping);
        refused(&mapping(1, 1, &[2, 1, 3]), ConfigError::Mapping);
        refused(&mapping(255, 1, &[200, 100, 0]), ConfigError::Mapping);
        // A header too long to complete on the first page.
        let long = [&id_header(2, 2, 0, 0)[..], &[0; 65_024 - 19 + 1]].concat();
        refused(&long, ConfigError::Header);
        // Allowed: a later minor version, with a field more, kept; silent
        // channels; every one of 255 channels from one stream.
        let later = [&id_header(15, 2, 0, 0)[..], &[0; 65_024 - 19]].concat();
        assert_eq!(Config::from_id_header(&later).unwrap().id_header(), later);
        let config = Config::from_id_header(&mapping(1, 3, &[2, 1, 2, 255, 0])).unwrap();
        assert_eq!((config.channels(), config.stream_count()), (3, 2));
        let config = Config::from_id_header(&mapping(255, 255, &[&[1, 0][..], &[0; 255]].concat()));
        assert_eq!(config.unwrap().channels(), 255);
        // The header ffmpeg gives libopus's stream, of mono at 48 kHz.
        let header = [
            0x4f, 0x70, 0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 0x01, 0x01, 0x38, 0x01, 0x80, 0xbb,
            0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        let config = Config::from_id_header(&header).unwrap();
        assert_eq!((config.channels(), config.pre_skip()), (1, 312));
        assert_eq!(config.stream_count(), 1);
    }

    #[test]
    fn a_long_identification_header_is_alone_on_the_first_page() {
        let later = [&id_header(2, 2, 0, 0)[..], &[7; 65_024 - 19]].concat();
        let config = Config::from_id_header(&later).unwrap();
        let ogg = write(Writer::new(config, "", 1), &[packet(3, 0)], None);
        let pages = read(&ogg);
        assert_eq!(pages[0].parts, [(later, true)]);
        assert_eq!(pages.len(), 3);
    }

    #[test]
    fn the_stream_does_not_depend_on_how_the_packets_are_given() {
        let audio: Vec<_> = (0..300).map(|i| packet(50 + i % 300, i as u8)).collect();
        let whole = write(
            Writer::new(stereo(312), "x", 3),
            &audio,
            Some(300 * 960 - 400),
        );
        // The pages as each push gives them, apart.
        let mut writer = Writer::new(stereo(312), "x", 3);
        let mut pages = vec![writer.header_pages().to_vec()];
        let mut out = |page: &[u8]| pages.push(page.to_vec());
        for packet in &audio {
            writer.push(packet, &mut out).unwrap();
        }
        writer.finish(Some(300 * 960 - 400), &mut out).unwrap();
        assert_eq!(pages.concat(), whole);
        // Another serial number changes the serial numbers and CRCs alone.
        let other = write(
            Writer::new(stereo(312), "x", 4),
            &audio,
            Some(300 * 960 - 400),
        );
        let (a, b) = (read(&whole), read(&other));
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(&b) {
            assert_eq!((a.serial_number, b.serial_number), (3, 4));
            assert_eq!(a.parts, b.parts);
            assert_eq!(a.granule_position, b.granule_position);
        }
    }
}

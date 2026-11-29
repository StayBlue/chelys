// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! Ogg Opus streams of packets that ffmpeg's libopus encoder made, written
//! anew by `chelys-ogg`, as ffmpeg reads and decodes them, compared with
//! the Ogg Opus files the packets came in, which ffmpeg presents from the
//! end of the pre-skip to the end of the input.

use std::f64::consts::TAU;

use chelys::ogg::opus::{Config, Writer};
use chelys_conformance::{Decoded, ffmpeg};
use chelys_ogg::internals::{self, Limits};

/// A sweep from 100 Hz up, `len` samples at 48 kHz in each of
/// `channels`, interleaved, each channel's a little higher and quieter
/// than the one before.
fn sweeps(channels: usize, len: usize) -> Vec<f32> {
    let fs = 48_000.0;
    (0..len)
        .flat_map(|t| {
            (0..channels).map(move |c| {
                let from = 100.0 * (1.0 + 0.2 * c as f64);
                let rise = (12_000.0 - from) / (2.0 * len as f64);
                let phase = TAU * (from + rise * t as f64) * t as f64 / fs;
                (0.4 / (1.0 + 0.1 * c as f64) * phase.sin()) as f32
            })
        })
        .collect()
}

/// A stream of `len` samples of `channels`: its Ogg Opus file as ffmpeg's
/// libopus encoder makes it, decoded as ffmpeg presents it, and its packets
/// as ffprobe splits them, with the identification header of their stream.
struct Stream {
    ogg: Vec<u8>,
    reference: Vec<f32>,
    id_header: Vec<u8>,
    packets: Vec<Vec<u8>>,
}

impl Stream {
    fn new(channels: usize, len: usize, frame_ms: f32) -> Self {
        let pcm = sweeps(channels, len);
        let ogg = ffmpeg::encode_opus(&pcm, channels, 64 * channels as u32, frame_ms);
        let reference = ffmpeg::decode_ogg(&ogg);
        assert_eq!(reference.diagnostics, "");
        assert_eq!(reference.samples.len(), pcm.len());
        let packets = ffmpeg::packets(&ogg, "opus");
        Self {
            ogg,
            reference: reference.samples,
            id_header: packets.config,
            packets: packets.packets,
        }
    }

    fn config(&self) -> Config {
        Config::from_id_header(&self.id_header).unwrap()
    }

    /// The stream of the packets, ending after `length` samples if given.
    fn write(&self, length: Option<u64>) -> Vec<u8> {
        self.write_with(Writer::new(self.config(), "chelys", 0x6368_656c), length)
    }

    fn write_with(&self, mut writer: Writer, length: Option<u64>) -> Vec<u8> {
        let mut ogg = writer.header_pages().to_vec();
        for packet in &self.packets {
            writer.push(packet, &mut ogg).unwrap();
        }
        writer.finish(length, &mut ogg).unwrap();
        ogg
    }

    /// Every sample the packets decode to after the pre-skip, the padding
    /// included, counted from the packets' TOC bytes and frame counts as
    /// RFC 6716 codes them, independently of the writer.
    fn after_pre_skip(&self) -> usize {
        let decodes_to: usize = self.packets.iter().map(|p| opus_duration(p)).sum();
        decodes_to - usize::from(self.config().pre_skip())
    }
}

/// The duration of an Opus packet, from its TOC byte and frame count.
fn opus_duration(packet: &[u8]) -> usize {
    let config = packet[0] >> 3;
    let frame = match config {
        0..=11 => [480, 960, 1920, 2880][usize::from(config % 4)],
        12..=15 => [480, 960][usize::from(config % 2)],
        _ => [120, 240, 480, 960][usize::from(config % 4)],
    };
    let frames = match packet[0] & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => usize::from(packet[1] & 0x3f),
    };
    frame * frames
}

/// The lengths of the tests, in samples at 48 kHz: from a sample, within
/// the pre-skip of 312, either side of the first packet's end after it and
/// of a packet's length, to a few seconds, which span pages.
const LENGTHS: [usize; 9] = [1, 312, 313, 648, 649, 959, 961, 48_000 + 123, 3 * 48_000];

fn decoded_ok(decoded: Decoded, context: &str) -> Vec<f32> {
    assert_eq!(decoded.diagnostics, "", "{context}");
    decoded.samples
}

/// ffmpeg reads the streams as Opus at 48 kHz of the input's channels, and
/// decodes them to exactly what it decodes from the Ogg Opus files: the
/// input, from the end of the pre-skip to the end that the last page's
/// granule position gives. In mono and stereo, of channel mapping family
/// 0, and in 5.1, of family 1, whose packets hold a packet of each of four
/// streams.
#[test]
fn ffmpeg_decodes_the_streams_as_the_ogg_opus_files() {
    for channels in [1, 2, 6] {
        for len in LENGTHS {
            let context = format!("{channels} channels, {len} samples");
            let stream = Stream::new(channels, len, 20.0);
            let family = if channels == 6 { 1 } else { 0 };
            assert_eq!(stream.id_header[18], family, "{context}");
            let ogg = stream.write(Some(len as u64));
            let probed = ffmpeg::probe_ogg(&ogg);
            assert_eq!(probed.codec_name, "opus", "{context}");
            assert_eq!(probed.sample_rate, 48_000, "{context}");
            assert_eq!(probed.channels, channels, "{context}");
            let decoded = decoded_ok(ffmpeg::decode_ogg(&ogg), &context);
            assert!(decoded == stream.reference, "{context}");
        }
    }
}

/// Without a length, the stream ends with every sample its packets decode
/// to, the padding after the input included, which ffmpeg presents after
/// the input.
#[test]
fn ffmpeg_decodes_a_stream_without_a_length_to_every_sample_after_the_pre_skip() {
    for channels in [1, 2, 6] {
        for len in [1, 961, 3 * 48_000 + 500] {
            let context = format!("{channels} channels, {len} samples");
            let stream = Stream::new(channels, len, 20.0);
            let decoded = decoded_ok(ffmpeg::decode_ogg(&stream.write(None)), &context);
            assert!(decoded.starts_with(&stream.reference), "{context}");
            assert_eq!(
                decoded.len(),
                stream.after_pre_skip() * channels,
                "{context}"
            );
        }
    }
}

/// ffmpeg decodes a stream whose comment header spans pages, the pages it
/// spans before the one it completes on of granule position -1, and whose
/// audio packets continue across pages, some of which end no packet, to
/// the samples of the Ogg Opus file of the same packets.
#[test]
fn ffmpeg_decodes_headers_and_packets_continued_across_pages() {
    let vendor = "chelys ".repeat(200);
    for channels in [1, 2, 6] {
        let len = 48_000 + 777;
        let stream = Stream::new(channels, len, 20.0);
        for segments in [1, 2, 5] {
            let context = format!("{channels} channels, {segments} segments");
            let limits = Limits {
                bytes: 1,
                span: 1,
                segments,
            };
            let writer = internals::opus_writer(stream.config(), &vendor, 3, limits);
            let ogg = stream.write_with(writer, Some(len as u64));
            // The second page, after the identification header's of one
            // segment: of the comment header, which it does not complete.
            let second = 28 + stream.id_header.len();
            let granule_position = &ogg[second + 6..second + 14];
            assert_eq!(granule_position, [0xff; 8], "{context}");
            let decoded = decoded_ok(ffmpeg::decode_ogg(&ogg), &context);
            assert!(decoded == stream.reference, "{context}");
        }
    }
}

/// Packets of 120 ms, the longest Opus has, which ffmpeg's libopus encoder
/// codes as packets of code 3, whose frame count gives their duration. The
/// streams decode as the Ogg Opus files do, from a sample to a few seconds.
#[test]
fn ffmpeg_decodes_streams_of_120_ms_packets_of_code_3() {
    for channels in [1, 2, 6] {
        for len in [1, 312, 5760 - 312, 5760 - 311, 3 * 48_000 + 500] {
            let context = format!("{channels} channels, {len} samples");
            let stream = Stream::new(channels, len, 120.0);
            for packet in &stream.packets {
                assert_eq!(packet[0] & 3, 3, "{context}");
                assert_eq!(opus_duration(packet), 5760, "{context}");
            }
            let decoded = decoded_ok(
                ffmpeg::decode_ogg(&stream.write(Some(len as u64))),
                &context,
            );
            assert!(decoded == stream.reference, "{context}");
        }
    }
}

/// Streams of different serial numbers, one written after another, chain:
/// ffmpeg decodes the chain of two to the lengths of each, and to exactly
/// what it decodes from the chain of the two Ogg Opus files. That is the
/// first's input, then the second's only nearly, as near as 2^-16, for
/// ffmpeg's decoding of the second differs a little from that of the
/// second alone, in the chain of the Ogg Opus files too.
#[test]
fn ffmpeg_decodes_chained_streams_as_the_chained_ogg_opus_files() {
    let (a, b) = (Stream::new(2, 48_000 + 5, 20.0), Stream::new(2, 2000, 20.0));
    let chain = [
        a.write_with(Writer::new(a.config(), "chelys", 1), Some(48_005)),
        b.write_with(Writer::new(b.config(), "chelys", 2), Some(2000)),
    ]
    .concat();
    let decoded = decoded_ok(ffmpeg::decode_ogg(&chain), "chain");
    let files = decoded_ok(ffmpeg::decode_ogg(&[&a.ogg[..], &b.ogg].concat()), "files");
    assert!(decoded == files);
    let (first, second) = decoded.split_at(a.reference.len());
    assert!(first == a.reference);
    assert_eq!(second.len(), b.reference.len());
    assert!((second.iter().zip(&b.reference)).all(|(x, y)| (x - y).abs() <= 1.0 / 65_536.0));
}

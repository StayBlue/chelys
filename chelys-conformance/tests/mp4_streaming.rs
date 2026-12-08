// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! MP4 files written as their packets come, their `moov` last, by
//! `StreamingWriter` and `StreamingEncoder`: in an `mdat` for each chunk,
//! of an output that cannot be sought, or in one `mdat` whose header is
//! written last, of one that can. ffmpeg, GStreamer and, of AAC, FAAD2
//! decode them, through every `mdat` to the `moov` after them, to exactly
//! what they decode from the files of the same packets written whole by
//! `Writer` and `Encoder`, whose decoding the other `mp4_` tests check
//! against the input.

use std::f64::consts::TAU;
use std::fs::File;
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use chelys::aac::{Config as AacConfig, Profile, Rate};
use chelys::mp4::aac::encode::{Encoder, StreamingEncoder};
use chelys::mp4::{StreamingWriter, Track, Writer, aac, alac, flac, opus};
use chelys_conformance::{Decoded, faad, ffmpeg, flac as flac_encoder, gstreamer};

/// A sweep from 100 Hz up, `len` samples at `sample_rate` in each of
/// `channels`, interleaved, each channel's a little higher and quieter
/// than the one before.
fn sweeps(sample_rate: u32, channels: usize, len: usize) -> Vec<f32> {
    let fs = f64::from(sample_rate);
    let top = (fs / 2.0).min(12_000.0);
    (0..len)
        .flat_map(|t| {
            (0..channels).map(move |c| {
                let from = 100.0 * (1.0 + 0.2 * c as f64);
                let rise = (top - from) / (2.0 * len.max(1) as f64);
                let phase = TAU * (from + rise * t as f64) * t as f64 / fs;
                (0.4 / (1.0 + 0.1 * c as f64) * phase.sin()) as f32
            })
        })
        .collect()
}

/// The sweeps as `bits`-bit integers.
fn integer_sweeps(sample_rate: u32, channels: usize, len: usize, bits: u32) -> Vec<i32> {
    let peak = f64::from((1u32 << (bits - 1)) - 1);
    (sweeps(sample_rate, channels, len).iter())
        .map(|&s| (f64::from(s) * peak).round() as i32)
        .collect()
}

/// `len` samples of white noise in each of `channels`, interleaved, as
/// `bits`-bit integers, at half the full scale: a signal that a lossless
/// coder cannot make much smaller, so that a second of it passes the
/// 1 MiB that a chunk of an output that cannot be sought holds.
fn noise(channels: usize, len: usize, bits: u32) -> Vec<i32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let half = 1i64 << (bits - 2);
    (0..len * channels)
        .map(|_| {
            // xorshift64
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % (2 * half as u64)) as i64 as i32 - half as i32
        })
        .collect()
}

/// The files of the same stream: written whole, by `Writer` or `Encoder`;
/// written as it comes to an output that cannot be sought, by `new`, in
/// chunks; and to one that can, by `new_seekable`, in one `mdat`.
struct Files {
    whole: Vec<u8>,
    chunked: Vec<u8>,
    sought: Vec<u8>,
}

impl Files {
    /// The files of `packets`, each given with its duration where it has
    /// one, of `length` samples.
    fn of_packets(
        track: impl Into<Track>,
        packets: &[(Vec<u8>, Option<u32>)],
        length: Option<u64>,
    ) -> Self {
        let track = track.into();
        let mut writer = Writer::new(track.clone());
        let mut chunked = StreamingWriter::new(track.clone(), Vec::new());
        let mut sought = StreamingWriter::new_seekable(track, Cursor::new(Vec::new()));
        for (packet, duration) in packets {
            match *duration {
                None => {
                    writer.push(packet).unwrap();
                    chunked.push(packet).unwrap();
                    sought.push(packet).unwrap();
                }
                Some(duration) => {
                    writer.push_with_duration(packet, duration).unwrap();
                    chunked.push_with_duration(packet, duration).unwrap();
                    sought.push_with_duration(packet, duration).unwrap();
                }
            }
        }
        let mut whole = Vec::new();
        writer.finish(length, &mut whole).unwrap();
        Self {
            whole,
            chunked: chunked.finish(length).unwrap(),
            sought: sought.finish(length).unwrap().into_inner(),
        }
    }

    /// The files of `pcm` as the AAC encoder codes it as `config` asks.
    fn of_pcm(config: AacConfig, pcm: &[f32]) -> Self {
        let mut encoder = Encoder::new(config).unwrap();
        let mut chunked = StreamingEncoder::new(config, Vec::new()).unwrap();
        let mut sought = StreamingEncoder::new_seekable(config, Cursor::new(Vec::new())).unwrap();
        encoder.encode_interleaved(pcm).unwrap();
        chunked.encode_interleaved(pcm).unwrap();
        sought.encode_interleaved(pcm).unwrap();
        let mut whole = Vec::new();
        let finished = encoder.finish(&mut whole).unwrap();
        let (chunked_finished, chunked) = chunked.finish().unwrap();
        let (sought_finished, sought) = sought.finish().unwrap();
        assert_eq!(chunked_finished, finished);
        assert_eq!(sought_finished, finished);
        Self {
            whole,
            chunked,
            sought: sought.into_inner(),
        }
    }

    /// Checks the files' layouts: the `moov` before the `mdat` of the file
    /// written whole, and after them of the others, one `mdat` for each
    /// chunk of the chunked file, as many as its `stsc` gives, in at most
    /// `runs` runs, and one `mdat` after a `free` box of 8 bytes of the
    /// sought file. Gives the number of chunks.
    fn check_layouts(&self, runs: usize, context: &str) -> u32 {
        let names = |file: &[u8]| -> Vec<String> {
            (top_level(file).into_iter())
                .map(|(name, _)| name)
                .collect()
        };
        assert_eq!(names(&self.whole), ["ftyp", "moov", "mdat"], "{context}");
        let chunked = names(&self.chunked);
        let chunks = stsc(&self.chunked);
        assert!(
            !chunks.is_empty() && chunks.len() <= runs,
            "{context}: {chunks:?}"
        );
        let count = chunk_count(&chunks, &self.chunked);
        let mut expected = vec!["ftyp".to_owned()];
        expected.extend((0..count).map(|_| "mdat".to_owned()));
        expected.push("moov".to_owned());
        assert_eq!(chunked, expected, "{context}: {chunks:?}");
        let sought = top_level(&self.sought);
        assert_eq!(
            names(&self.sought),
            ["ftyp", "free", "mdat", "moov"],
            "{context}"
        );
        assert_eq!(sought[1].1, 8, "{context}");
        assert_eq!(stsc(&self.sought).len(), 1, "{context}");
        count
    }

    /// Checks that `decode` decodes the chunked and sought files to exactly
    /// what it decodes the file written whole to, and gives that.
    fn decode_alike(
        &self,
        name: &str,
        decode: impl Fn(&[u8]) -> Decoded,
        context: &str,
    ) -> Vec<f32> {
        let whole = decoded_ok(decode(&self.whole), &format!("{context}: {name}, whole"));
        for (layout, file) in [("chunked", &self.chunked), ("sought", &self.sought)] {
            let context = format!("{context}: {name}, {layout}");
            let decoded = decoded_ok(decode(file), &context);
            assert_eq!(decoded.len(), whole.len(), "{context}");
            assert!(decoded == whole, "{context}");
        }
        whole
    }
}

fn decoded_ok(decoded: Decoded, context: &str) -> Vec<f32> {
    assert_eq!(decoded.diagnostics, "", "{context}");
    decoded.samples
}

/// The name and size of each box at the top level of `file`, as chelys
/// writes them: a 32-bit size, or 1 and a 64-bit `largesize` after the
/// type.
fn top_level(file: &[u8]) -> Vec<(String, u64)> {
    let mut boxes = Vec::new();
    let mut at = 0;
    while at < file.len() {
        let (name, size, _) = box_at(file, at);
        boxes.push((name, size));
        at += usize::try_from(size).unwrap();
    }
    assert_eq!(at, file.len());
    boxes
}

/// The name, size and header's length of the box at `at` in `bytes`.
fn box_at(bytes: &[u8], at: usize) -> (String, u64, usize) {
    let size = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap());
    let name = String::from_utf8(bytes[at + 4..at + 8].to_vec()).unwrap();
    match size {
        1 => {
            let size = u64::from_be_bytes(bytes[at + 8..at + 16].try_into().unwrap());
            (name, size, 16)
        }
        0 => panic!("a box to the file's end"),
        _ => (name, u64::from(size), 8),
    }
}

/// The payload of the box found by `path` from the top level of `file`.
fn find<'a>(file: &'a [u8], path: &[&str]) -> &'a [u8] {
    let mut bytes = file;
    for name in path {
        let mut at = 0;
        bytes = loop {
            assert!(at < bytes.len(), "no {name} in {path:?}");
            let (found, size, header) = box_at(bytes, at);
            let end = at + usize::try_from(size).unwrap();
            if found == *name {
                break &bytes[at + header..end];
            }
            at = end;
        };
    }
    bytes
}

/// The runs of the `SampleToChunkBox` of the file's one track: of each,
/// its first chunk and its samples per chunk.
fn stsc(file: &[u8]) -> Vec<(u32, u32)> {
    let path = ["moov", "trak", "mdia", "minf", "stbl", "stsc"];
    let payload = find(file, &path);
    let word = |at: usize| u32::from_be_bytes(payload[at..at + 4].try_into().unwrap());
    (0..word(4) as usize)
        .map(|i| (word(8 + 12 * i), word(12 + 12 * i)))
        .collect()
}

/// The number of chunks of the file's track, as its `stco` gives it,
/// checked against the runs of its `stsc`.
fn chunk_count(runs: &[(u32, u32)], file: &[u8]) -> u32 {
    let path = ["moov", "trak", "mdia", "minf", "stbl", "stco"];
    let stco = find(file, &path);
    let count = u32::from_be_bytes(stco[4..8].try_into().unwrap());
    assert!(runs.last().is_none_or(|&(first, _)| first <= count));
    count
}

/// AAC LC, HE-AAC and HE-AAC v2 that chelys's encoder codes: ffmpeg, with
/// the edit list and without it, GStreamer and FAAD2 decode the streamed
/// files to what they decode of the files written whole, at sample rates
/// from 8 to 48 kHz, in mono and stereo. The chunked files hold a chunk
/// for each second of frames, of as many frames, and a last chunk of
/// those left.
#[test]
fn aac_streamed_by_the_encoder_decodes_as_written_whole() {
    let config = |sample_rate, channels, bits_per_second| {
        AacConfig::new(sample_rate, channels, Rate::Constant { bits_per_second })
    };
    let cases = [
        (44_100, 2, config(44_100, 2, 128_000)),
        (48_000, 1, config(48_000, 1, 64_000)),
        (8_000, 2, config(8_000, 2, 24_000)),
        (44_100, 2, config(44_100, 2, 48_000).profile(Profile::He)),
        (48_000, 2, config(48_000, 2, 32_000).profile(Profile::HeV2)),
    ];
    for (sample_rate, channels, config) in cases {
        let context = format!("{config:?}");
        let len = 3 * sample_rate as usize + 777;
        let pcm = sweeps(sample_rate, channels, len);
        let files = Files::of_pcm(config, &pcm);
        let chunks = files.check_layouts(2, &context);
        assert!(chunks >= 3, "{context}: {chunks}");
        let decoded = files.decode_alike("ffmpeg", ffmpeg::decode_mp4, &context);
        assert!(!decoded.is_empty(), "{context}");
        files.decode_alike(
            "ffmpeg ignoring edits",
            ffmpeg::decode_mp4_ignoring_edits,
            &context,
        );
        files.decode_alike("GStreamer", gstreamer::decode_mp4, &context);
        files.decode_alike("FAAD2", faad::decode_mp4, &context);
    }
}

/// AAC LC that ffmpeg's native AAC encoder codes, given as packets, with
/// its delay: ffmpeg, GStreamer and FAAD2 decode the streamed files to what
/// they decode of the files written whole.
#[test]
fn aac_packets_streamed_decode_as_written_whole() {
    for (sample_rate, channels) in [(44_100, 2), (48_000, 6)] {
        let context = format!("{sample_rate} Hz, {channels} channels");
        let len = 3 * sample_rate as usize + 123;
        let pcm = sweeps(sample_rate, channels, len);
        let m4a = ffmpeg::encode_aac(&pcm, sample_rate, channels, 64 * channels as u32);
        let stream = ffmpeg::packets(&m4a, "m4a");
        let delay = u32::try_from(stream.initial_padding).unwrap();
        let config = aac::Config::from_audio_specific_config(&stream.config, Some(delay)).unwrap();
        let packets: Vec<_> = stream.packets.into_iter().map(|p| (p, None)).collect();
        let files = Files::of_packets(config, &packets, Some(len as u64));
        files.check_layouts(2, &context);
        let decoded = files.decode_alike("ffmpeg", ffmpeg::decode_mp4, &context);
        assert_eq!(decoded.len(), len * channels, "{context}");
        files.decode_alike("GStreamer", gstreamer::decode_mp4, &context);
        files.decode_alike("FAAD2", faad::decode_mp4, &context);
    }
}

/// FLAC that the `flac` program codes: ffmpeg and GStreamer decode the
/// streamed files to what they decode of the files written whole. Of 24-bit
/// noise in 5.1 at 96 kHz, a second of frames passes the 1 MiB a chunk
/// holds, so the chunks hold fewer frames, as many as the first held.
#[test]
fn flac_streamed_decodes_as_written_whole() {
    let cases = [
        (
            44_100,
            2,
            16,
            integer_sweeps(44_100, 2, 3 * 44_100 + 123, 16),
        ),
        (96_000, 6, 24, noise(6, 3 * 96_000 + 123, 24)),
    ];
    for (sample_rate, channels, bits, pcm) in cases {
        let context = format!("{sample_rate} Hz, {channels} channels, {bits} bits");
        let file = flac_encoder::encode(&pcm, sample_rate, channels, bits, 4096);
        let stream = ffmpeg::packets(&file, "flac");
        let config = flac::Config::from_streaminfo(&stream.config).unwrap();
        let packets: Vec<_> = stream.packets.into_iter().map(|p| (p, None)).collect();
        let files = Files::of_packets(config, &packets, None);
        let chunks = files.check_layouts(3, &context);
        let per_second = (sample_rate as usize).div_ceil(4096);
        let lowered = stsc(&files.chunked)[0].1 as usize;
        if bits == 24 {
            assert!(lowered < per_second, "{context}: {lowered}");
        } else {
            assert_eq!(lowered, per_second, "{context}");
        }
        assert_eq!(
            chunks as usize,
            packets.len().div_ceil(lowered),
            "{context}"
        );
        let decoded = files.decode_alike("ffmpeg", ffmpeg::decode_mp4, &context);
        assert_eq!(decoded.len(), pcm.len(), "{context}");
        files.decode_alike("GStreamer", gstreamer::decode_flac_mp4, &context);
    }
}

/// ALAC that ffmpeg's ALAC encoder codes, given as packets with their
/// durations, the last shorter: ffmpeg and GStreamer decode the streamed
/// files to what they decode of the files written whole, of noise too, of
/// which a second passes the 1 MiB a chunk holds.
#[test]
fn alac_streamed_decodes_as_written_whole() {
    let cases = [
        (
            48_000,
            2,
            16,
            integer_sweeps(48_000, 2, 3 * 48_000 + 123, 16),
        ),
        (96_000, 6, 24, noise(6, 3 * 96_000 + 123, 24)),
    ];
    for (sample_rate, channels, bits, pcm) in cases {
        let context = format!("{sample_rate} Hz, {channels} channels, {bits} bits");
        let m4a = ffmpeg::encode_alac(&pcm, sample_rate, channels, bits);
        let stream = ffmpeg::packets(&m4a, "m4a");
        let config = alac::Config::from_magic_cookie(&stream.config[12..]).unwrap();
        let packets: Vec<_> = (stream.packets.into_iter())
            .zip(&stream.durations)
            .map(|(p, &d)| (p, Some(u32::try_from(d).unwrap())))
            .collect();
        let files = Files::of_packets(config, &packets, None);
        let chunks = files.check_layouts(3, &context);
        assert!(chunks >= 3, "{context}: {chunks}");
        let decoded = files.decode_alike("ffmpeg", ffmpeg::decode_mp4, &context);
        assert_eq!(decoded.len(), pcm.len(), "{context}");
        let gstreamer = |file: &[u8]| gstreamer::decode_alac_mp4(file, sample_rate);
        files.decode_alike("GStreamer", gstreamer, &context);
    }
}

/// Opus that ffmpeg's libopus encoder codes, in packets of 20 and of
/// 2.5 ms: ffmpeg and GStreamer decode the streamed files to what they
/// decode of the files written whole, the pre-skip and the padding after
/// the input left out by the edit list.
#[test]
fn opus_streamed_decodes_as_written_whole() {
    for (channels, frame_ms) in [(2, 20.0), (1, 2.5), (6, 20.0)] {
        let context = format!("{channels} channels, {frame_ms} ms");
        let len = 3 * 48_000 + 123;
        let pcm = sweeps(48_000, channels, len);
        let ogg = ffmpeg::encode_opus(&pcm, channels, 64 * channels as u32, frame_ms);
        let stream = ffmpeg::packets(&ogg, "opus");
        let shortest = (frame_ms * 48.0) as u32;
        let config = (opus::Config::from_id_header(&stream.config).unwrap())
            .shortest_packet(shortest)
            .unwrap();
        let packets: Vec<_> = stream.packets.into_iter().map(|p| (p, None)).collect();
        let files = Files::of_packets(config, &packets, Some(len as u64));
        files.check_layouts(2, &context);
        let decoded = files.decode_alike("ffmpeg", ffmpeg::decode_mp4, &context);
        assert_eq!(decoded.len(), len * channels, "{context}");
        files.decode_alike("GStreamer", gstreamer::decode_opus_mp4, &context);
    }
}

/// A file of no packets has no `mdat`, whether its output can be sought or
/// not, and one of a packet a single `mdat`: ffmpeg decodes them to what it
/// decodes of the files written whole, of no sample and of the packet's,
/// and GStreamer the file of a packet. Of no packets, GStreamer finds no
/// stream it can play in any of the files, written whole or not.
#[test]
fn files_of_no_packet_and_of_one_decode_as_written_whole() {
    let pcm = integer_sweeps(44_100, 2, 1000, 16);
    let m4a = ffmpeg::encode_alac(&pcm, 44_100, 2, 16);
    let stream = ffmpeg::packets(&m4a, "m4a");
    let config = alac::Config::from_magic_cookie(&stream.config[12..]).unwrap();
    assert_eq!(stream.packets.len(), 1);
    let one = [(stream.packets[0].clone(), Some(1000))];
    for (packets, len) in [(&one[..0], 0), (&one[..], 1000)] {
        let context = format!("{} packets", packets.len());
        let files = Files::of_packets(config.clone(), packets, None);
        let names = |file: &[u8]| -> Vec<String> {
            top_level(file).into_iter().map(|(name, _)| name).collect()
        };
        let decoded = files.decode_alike("ffmpeg", ffmpeg::decode_mp4, &context);
        assert_eq!(decoded.len(), len * 2, "{context}");
        let gstreamer = |file: &[u8]| gstreamer::decode_alac_mp4(file, 44_100);
        if packets.is_empty() {
            assert_eq!(names(&files.chunked), ["ftyp", "moov"], "{context}");
            assert_eq!(names(&files.sought), ["ftyp", "moov"], "{context}");
            for file in [&files.whole, &files.chunked, &files.sought] {
                let file = file.clone();
                let Err(failed) = std::panic::catch_unwind(|| gstreamer(&file)) else {
                    panic!("{context}: GStreamer decoded a file of no packet");
                };
                let message = failed.downcast_ref::<String>().map_or("", String::as_str);
                assert!(
                    message.contains("no playable streams"),
                    "{context}: {message}"
                );
            }
        } else {
            assert_eq!(files.check_layouts(1, &context), 1, "{context}");
            files.decode_alike("GStreamer", gstreamer, &context);
        }
    }
}

/// A file in the system's temporary directory, removed on drop, which
/// leaves a hole for each write of `zeros`, the very slice, rather than
/// write it, so that a file of gigabytes of zeros takes little room, in
/// memory or on disk.
struct SparseFile<'a> {
    path: PathBuf,
    file: File,
    zeros: &'a [u8],
}

impl<'a> SparseFile<'a> {
    fn new(zeros: &'a [u8]) -> Self {
        assert!(zeros.iter().all(|&b| b == 0));
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "chelys-sparse-{}-{}.mp4",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        let file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        Self { path, file, zeros }
    }

    /// The bytes from `at` on, `len` of them.
    fn read_at(&mut self, at: u64, len: usize) -> Vec<u8> {
        let mut bytes = vec![0; len];
        self.file.seek(SeekFrom::Start(at)).unwrap();
        self.file.read_exact(&mut bytes).unwrap();
        bytes
    }

    /// The name, start, size and header's length of each box at the file's
    /// top level.
    fn top_level(&mut self) -> Vec<(String, u64, u64, usize)> {
        let len = self.file.metadata().unwrap().len();
        let mut boxes = Vec::new();
        let mut at = 0;
        while at < len {
            let (name, size, header) = box_at(&self.read_at(at, 16), 0);
            boxes.push((name, at, size, header));
            at += size;
        }
        assert_eq!(at, len);
        boxes
    }
}

impl Write for SparseFile<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if std::ptr::eq(buf, self.zeros) {
            self.file.seek(SeekFrom::Current(buf.len() as i64))?;
            Ok(buf.len())
        } else {
            self.file.write(buf)
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Seek for SparseFile<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
}

impl Drop for SparseFile<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Files whose packets run past 4 GiB: a second of AAC LC that chelys's
/// encoder codes, then 2203 packets of 2 MiB of zeros, which are not
/// decoded, then the stream's every packet, written to a file on disk that
/// leaves holes for the zeros. The chunked file has an `mdat` for each
/// packet of zeros, which no chunk's buffer holds, and gives its chunks'
/// offsets in a `ChunkLargeOffsetBox`; the sought file has one `mdat`, of
/// a 64-bit size, whose one chunk starts before 4 GiB. ffmpeg, seeking into the last packets, decodes
/// them as it decodes the file of the stream alone, written whole, from as
/// far into it, and ffprobe reads their bytes from past 4 GiB; GStreamer's
/// `qtdemux` gives the last packets' bytes as it does of that file, 48 s
/// later, the duration of the packets before them.
#[test]
fn files_past_4_gib_give_64_bit_offsets() {
    use chelys::aac::{Encoder as Frames, Framing};
    const FILLER: usize = 2203;
    const FILLER_BYTES: usize = 2 << 20;
    let (sample_rate, channels) = (48_000, 2);
    let pcm = sweeps(sample_rate, channels, 4 * sample_rate as usize);
    let config = AacConfig::new(
        sample_rate,
        channels,
        Rate::Constant {
            bits_per_second: 128_000,
        },
    );
    let mut frames = Frames::new(config.framing(Framing::Raw)).unwrap();
    let mut packets = Vec::new();
    let mut out = |frame: &[u8]| packets.push(frame.to_vec());
    frames.encode_interleaved(&pcm, &mut out).unwrap();
    let asc = frames.audio_specific_config();
    let delay = u32::try_from(frames.delay()).unwrap();
    frames.finish(&mut out);
    let config = aac::Config::from_audio_specific_config(&asc, Some(delay)).unwrap();
    // The packets before the stream's: a second's, then the zeros, 2250
    // packets of 1024 samples, 48 s.
    let head = 2250 - FILLER;
    assert_eq!(head, 47);
    let zeros = vec![0; FILLER_BYTES];
    let before: Vec<&[u8]> = (packets[..head].iter().map(Vec::as_slice))
        .chain((0..FILLER).map(|_| &zeros[..]))
        .collect();
    let mut reference = Writer::new(config.clone());
    for packet in &packets {
        reference.push(packet).unwrap();
    }
    let mut whole = Vec::new();
    reference.finish(None, &mut whole).unwrap();
    let reference_path = SparseFile::new(&[]);
    std::fs::write(&reference_path.path, &whole).unwrap();
    let gst_reference = gstreamer::packet_checksums_mp4_file(&reference_path.path);
    // qtdemux gives no packet that ends before the edit starts, the first.
    assert_eq!(gst_reference.len(), packets.len() - 1);
    let (into, offset) = (1.37, 48.0);
    let ffmpeg_reference = decoded_ok(ffmpeg::decode_mp4_seeking(&whole, into), "reference");
    assert!(!ffmpeg_reference.is_empty());

    for seekable in [false, true] {
        let context = if seekable { "sought" } else { "chunked" };
        let mut file = SparseFile::new(&zeros);
        {
            let mut writer = if seekable {
                StreamingWriter::new_seekable(config.clone(), &mut file)
            } else {
                StreamingWriter::new(config.clone(), &mut file)
            };
            for packet in before
                .iter()
                .copied()
                .chain(packets.iter().map(Vec::as_slice))
            {
                writer.push(packet).unwrap();
            }
            writer.finish(None).unwrap();
        }
        // The zeros are holes: the file takes little room, though it holds
        // more than 4 GiB.
        let metadata = file.file.metadata().unwrap();
        assert!(metadata.len() > 1 << 32, "{context}");
        assert!(metadata.blocks() * 512 < 64 << 20, "{context}");
        let boxes = file.top_level();
        let names: Vec<&str> = boxes.iter().map(|b| b.0.as_str()).collect();
        let (moov_name, moov_at, moov_size, _) = boxes.last().unwrap().clone();
        assert_eq!(moov_name, "moov", "{context}");
        let moov = file.read_at(moov_at, usize::try_from(moov_size).unwrap());
        let tables = find(&moov, &["moov", "trak", "mdia", "minf", "stbl"]);
        let names_in = |bytes: &[u8]| -> Vec<String> {
            let mut names = Vec::new();
            let mut at = 0;
            while at < bytes.len() {
                let (name, size, _) = box_at(bytes, at);
                names.push(name);
                at += usize::try_from(size).unwrap();
            }
            names
        };
        let tables = names_in(tables);
        // The one chunk of the sought file starts before 4 GiB.
        let offsets = if seekable { "stco" } else { "co64" };
        let other = if seekable { "co64" } else { "stco" };
        assert!(tables.iter().any(|n| n == offsets), "{context}: {tables:?}");
        assert!(!tables.iter().any(|n| n == other), "{context}: {tables:?}");
        if seekable {
            assert_eq!(names, ["ftyp", "mdat", "moov"], "{context}");
            let (_, _, size, header) = boxes[1];
            assert_eq!(header, 16, "{context}");
            assert!(size > u64::from(u32::MAX), "{context}");
        } else {
            let tail_chunks = packets.len().div_ceil(head);
            assert_eq!(names.len(), 2 + 1 + FILLER + tail_chunks, "{context}");
            assert!(
                names[1..names.len() - 1].iter().all(|&n| n == "mdat"),
                "{context}"
            );
        }

        let decoded = ffmpeg::decode_mp4_file_seeking(&file.path, offset + into);
        let decoded = decoded_ok(decoded, context);
        assert_eq!(decoded.len(), ffmpeg_reference.len(), "{context}");
        assert!(decoded == ffmpeg_reference, "{context}");

        let read = ffmpeg::packets_at(&file.path, offset + into, 3);
        assert_eq!(read.len(), 3, "{context}");
        let first = (packets.iter())
            .position(|packet| *packet == read[0].1)
            .unwrap_or_else(|| panic!("{context}: not a packet of the stream"));
        for (i, (pos, bytes)) in read.iter().enumerate() {
            assert!(*pos > u64::from(u32::MAX), "{context}: {pos}");
            assert!(*bytes == packets[first + i], "{context}");
            assert!(file.read_at(*pos, bytes.len()) == *bytes, "{context}");
        }

        let gst = gstreamer::packet_checksums_mp4_file(&file.path);
        assert_eq!(gst.len(), before.len() - 1 + packets.len(), "{context}");
        for ((time, hash), (reference_time, reference_hash)) in
            gst[before.len()..].iter().zip(&gst_reference)
        {
            assert_eq!(hash, reference_hash, "{context}");
            assert_eq!(*time, reference_time + 48_000_000_000, "{context}");
        }
    }
}

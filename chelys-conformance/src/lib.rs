// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! Harness for checking chelys output against external decoders.
//!
//! The decoders are run as separate programs and treated strictly as black
//! boxes: only their observable output is used. A missing decoder is a test
//! failure, not a skip.
//!
//! Where the standard leaves a gap that a decoded test settled, the library
//! says "Settled by decoding with" the decoders that settled it and names
//! the test. That evidence was recorded with ffmpeg n9.1, mpg123 1.33.7
//! and LAME 4.0 (64-bit), for AAC with ffmpeg n9.1 and FAAD2 2.11.4, for
//! Vorbis and Opus, in Ogg streams of `chelys-ogg` (see [`ogg`]), with
//! ffmpeg n9.1, and for MP4 files with ffmpeg n9.1 and GStreamer 1.28.9,
//! through `qtdemux`, gst-libav 1.28.9's `avdec_aac` and `avdec_alac`,
//! gst-plugins-good 1.28.9's `flacdec`, gst-plugins-base 1.28.9's
//! `opusdec`, `audiosegmentclip`, and gst-plugins-bad 1.28.9's
//! `checksumsink` (see [`gstreamer`]); other versions could decode
//! differently. `avdec_aac` and `avdec_alac` wrap the system's ffmpeg
//! decoders, those of ffmpeg n9.1, so that GStreamer's evidence of AAC and
//! ALAC is of its reading of the file, not of an independent decoder;
//! `flacdec` wraps libFLAC, and `opusdec` libopus.
//!
//! The FLAC, Opus, AAC-LC and ALAC packets that `chelys-mp4`'s tests write
//! in MP4 files, and the Opus packets that `chelys-ogg`'s write in Ogg
//! streams, are made by encoders run as black boxes, and split into
//! packets by ffprobe (see [`ffmpeg::packets`]): FLAC by the `flac` program
//! 1.5.0 (see [`flac`]), Opus by ffmpeg n9.1's `libopus` encoder, of
//! libopus 1.6.1 (see [`ffmpeg::encode_opus`]), AAC-LC by ffmpeg n9.1's
//! native AAC encoder (see [`ffmpeg::encode_aac`]), and ALAC by ffmpeg
//! n9.1's ALAC encoder (see [`ffmpeg::encode_alac`]).
//!
//! Quality is graded with PEAQ (ITU-R BS.1387) as GstPEAQ computes it, also
//! as a black box (see [`peaq`]). Its grades were recorded with GstPEAQ
//! 0.6.1, which states that it does not meet the recommendation's
//! conformance requirements. A second opinion is ViSQOL's (google/visqol)
//! in its audio mode, a black box as well: its scores were recorded with
//! visqol-jax 0.0.1, the port of ViSQOL 3.3.3 in that repository, at commit
//! a1598b1.
//!
//! LAME's encoder is run as a black box too, as a benchmark: only the PEAQ
//! grades of its decoded output are compared with chelys's. The benchmark
//! was run with LAME 4.0 (64-bit). For AAC, ffmpeg's native AAC encoder is
//! the benchmark, run alike at its default settings apart from the bitrate,
//! with ffmpeg n9.1, for its grades and for its encoding speed, timed as a
//! whole process. For HE-AAC and HE-AAC v2, FDK AAC's encoder is the
//! benchmark, run through `fdkaac` at its default settings apart from the
//! profile and the bitrate, for its grades: with `fdkaac` 1.0.9 and FDK AAC
//! 3.0.0. For Vorbis, the benchmarks are aoTuV beta6.03 (2020),
//! run through ffmpeg's `libvorbis` encoder with aoTuV's library in place
//! of libvorbis, and ffmpeg's native Vorbis encoder, each at its default
//! settings apart from its quality level: with ffmpeg n9.0.2 at 96, 128 and
//! 160 kbit/s, and with ffmpeg n9.1 at 192 kbit/s.

pub mod faad;
pub mod ffmpeg;
pub mod flac;
pub mod gstreamer;
pub mod lame;
pub mod mpg123;
pub mod ogg;
pub mod peaq;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A decoder, run as a black box, with the name it is reported by.
#[derive(Clone, Copy)]
pub struct Decoder {
    pub name: &'static str,
    pub decode: fn(&[u8]) -> Decoded,
    /// The sampling frequency in Hz that the decoder reads from a stream.
    pub sample_rate: fn(&[u8]) -> u32,
}

/// Every decoder that MP3 streams are checked against.
pub const DECODERS: [Decoder; 3] = [
    Decoder {
        name: "ffmpeg",
        decode: ffmpeg::decode_mp3,
        sample_rate: |stream| ffmpeg::probe_mp3(stream).sample_rate,
    },
    Decoder {
        name: "mpg123",
        decode: mpg123::decode_mp3,
        sample_rate: mpg123::sample_rate,
    },
    Decoder {
        name: "LAME",
        decode: lame::decode_mp3,
        sample_rate: lame::sample_rate,
    },
];

/// A decoded stream.
pub struct Decoded {
    /// Interleaved 32-bit float PCM, as the decoder produced it, or converted
    /// to it from the decoder's integer samples.
    pub samples: Vec<f32>,
    /// Anything the decoder logged, at error level where it has levels.
    pub diagnostics: String,
}

/// A file in the system temporary directory, removed on drop.
struct TempFile(PathBuf);

impl TempFile {
    fn new(extension: &str, contents: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "chelys-{}-{}.{extension}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, contents).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The sampling frequency in the `fmt ` chunk of a WAV file.
fn wav_sample_rate(wav: &[u8]) -> u32 {
    let fmt = wav_fmt(wav);
    u32::from_le_bytes(fmt[4..8].try_into().unwrap())
}

/// The number of channels in the `fmt ` chunk of a WAV file.
fn wav_channels(wav: &[u8]) -> u16 {
    let fmt = wav_fmt(wav);
    u16::from_le_bytes(fmt[2..4].try_into().unwrap())
}

/// The body of the `fmt ` chunk of a WAV file.
fn wav_fmt(wav: &[u8]) -> &[u8] {
    assert!(
        wav.starts_with(b"RIFF") && wav.get(8..12) == Some(b"WAVE"),
        "not a WAV file"
    );
    let mut chunk = 12;
    while let Some(header) = wav.get(chunk..chunk + 8) {
        let len = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
        if &header[..4] == b"fmt " {
            return &wav[chunk + 8..chunk + 8 + len];
        }
        chunk += 8 + len + len % 2;
    }
    panic!("no fmt chunk in the WAV file");
}

/// Runs `command` to completion, and panics if it cannot be run or fails.
fn run(command: &mut Command) -> Output {
    let program = command.get_program().to_string_lossy().into_owned();
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("could not run {program} (is it on PATH?): {e}"));
    assert!(
        output.status.success(),
        "{program} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The Xing/Info tag ("Mp3 Info Tag rev 1 specifications - draft 0"), as
//! ffmpeg, mpg123 and LAME read it.

use std::f64::consts::TAU;

use chelys::mp3::DELAY;
use chelys_conformance::{DECODERS, Decoder, ffmpeg, lame, mpg123};
use chelys_mp3::internals::header::{Bitrate, Flags, Mode, SamplingFrequency};
use chelys_mp3::internals::rate::{MeanRate, StreamRate, VariableRate, VariableTarget};
use chelys_mp3::internals::side_info::SideInfo;
use chelys_mp3::internals::{StreamConfig, encode_pcm_with_info_tag, info_tag};

/// A tone that rises in pitch, so that only one lag lines it up.
fn chirp(fs: SamplingFrequency, len: usize) -> Vec<f64> {
    let hz = f64::from(fs.hz());
    (0..len)
        .map(|t| {
            let s = t as f64 / hz;
            let rise = hz / 8.0 * t as f64 / len as f64;
            0.3 * (TAU * (200.0 + rise) * s).sin()
        })
        .collect()
}

/// The SNR in dB of `output` against `input`, with `output` behind by
/// `lag`, over the input away from its ends.
fn snr(input: &[f64], output: &[f32], lag: isize) -> f64 {
    let (signal, noise) = (2000..input.len() - 2000).fold((0.0, 0.0), |(s, n), t| {
        let x = input[t];
        let y = f64::from(output[(t as isize + lag) as usize]);
        (s + x * x, n + (x - y) * (x - y))
    });
    10.0 * (signal / noise).log10()
}

/// Whether `output` lines up with `input` at `lag` and not at the lags
/// beside it: some of the bitrates are low, and the chirp decodes noisily
/// at them, but a lag one sample off is worse still.
fn lines_up(input: &[f64], output: &[f32], lag: isize) -> Result<(), String> {
    let [early, exact, late] = [lag - 1, lag, lag + 1].map(|lag| snr(input, output, lag));
    match exact > early + 3.0 && exact > late + 3.0 {
        true => Ok(()),
        false => Err(format!(
            "{early:.1}, {exact:.1}, {late:.1} dB at lags {}, {lag}, {}",
            lag - 1,
            lag + 1
        )),
    }
}

/// The first channel of interleaved samples.
fn first_channel(samples: &[f32], channels: usize) -> Vec<f32> {
    samples.iter().step_by(channels).copied().collect()
}

/// At every sampling frequency, in one channel and two, at constant, mean
/// and variable bitrates, by the noise and from a budget, with and without
/// the error check:
///
/// - ffmpeg, mpg123 and LAME give the input exactly: as many samples, lined
///   up to the sample. They skip the tag's frame and the encoder delay and
///   529 samples more, and leave out the padding at the end, which they
///   could not do were the delays or the frame count misplaced or misread.
/// - ffprobe gives the input's duration.
#[test]
fn decoders_read_the_tag_at_every_sampling_frequency() {
    use SamplingFrequency::*;
    let at = |fs: SamplingFrequency, kbps| Bitrate::from_kbps(fs.version(), kbps).unwrap();
    let ms = Mode::JointStereo {
        intensity_stereo: false,
        ms_stereo: true,
    };
    let cases = [
        (Hz44100, StreamRate::Constant(at(Hz44100, 128)), ms, false),
        (
            Hz48000,
            StreamRate::Constant(at(Hz48000, 32)),
            Mode::Stereo,
            true,
        ),
        (
            Hz32000,
            StreamRate::Variable(VariableRate {
                lowest: at(Hz32000, 32),
                highest: at(Hz32000, 320),
                target: VariableTarget::Noise {
                    noise_offset_db: 0.0,
                },
            }),
            Mode::SingleChannel,
            false,
        ),
        (
            Hz22050,
            StreamRate::Mean(MeanRate::new(Hz22050.version(), 50_000).unwrap()),
            ms,
            true,
        ),
        (
            Hz24000,
            StreamRate::Constant(at(Hz24000, 8)),
            Mode::SingleChannel,
            false,
        ),
        (
            Hz16000,
            StreamRate::Variable(VariableRate {
                lowest: at(Hz16000, 8),
                highest: at(Hz16000, 160),
                target: VariableTarget::Noise {
                    noise_offset_db: 0.0,
                },
            }),
            Mode::Stereo,
            false,
        ),
        (
            Hz44100,
            StreamRate::Variable(VariableRate {
                lowest: at(Hz44100, 32),
                highest: at(Hz44100, 320),
                target: VariableTarget::Budget {
                    bits_per_second: 192_000,
                    typical_excess_db: 4.5,
                },
            }),
            ms,
            true,
        ),
        (
            Hz24000,
            StreamRate::Variable(VariableRate {
                lowest: at(Hz24000, 8),
                highest: at(Hz24000, 160),
                target: VariableTarget::Budget {
                    bits_per_second: 48_000,
                    typical_excess_db: 4.1,
                },
            }),
            Mode::SingleChannel,
            false,
        ),
        (Hz11025, StreamRate::Constant(at(Hz11025, 32)), ms, false),
        (
            Hz12000,
            StreamRate::Constant(at(Hz12000, 8)),
            Mode::SingleChannel,
            true,
        ),
        (
            Hz8000,
            StreamRate::Variable(VariableRate {
                lowest: at(Hz8000, 8),
                highest: at(Hz8000, 64),
                target: VariableTarget::Noise {
                    noise_offset_db: 0.0,
                },
            }),
            Mode::SingleChannel,
            false,
        ),
    ];
    std::thread::scope(|scope| {
        for (fs, rate, mode, crc_protected) in cases {
            scope.spawn(move || {
                let config = StreamConfig {
                    rate,
                    sampling_frequency: fs,
                    mode,
                    crc_protected,
                    flags: Flags::default(),
                };
                let len = fs.hz() as usize * 3 / 5 + 123;
                let input = chirp(fs, len);
                let channels = mode.channels();
                let stream = match channels {
                    1 => encode_pcm_with_info_tag(&config, &[&input]),
                    _ => encode_pcm_with_info_tag(&config, &[&input, &input]),
                };
                let case = format!("{fs:?}, {rate:?}, {mode:?}, error check {crc_protected}");

                for Decoder { name, decode, .. } in DECODERS {
                    let decoded = decode(&stream);
                    assert_eq!(decoded.diagnostics, "", "{name}, {case}");
                    let output = first_channel(&decoded.samples, channels);
                    assert_eq!(output.len(), len, "{name}, {case}");
                    if let Err(snrs) = lines_up(&input, &output, 0) {
                        panic!("{name}, {case}: {snrs}");
                    }
                }

                let duration = ffmpeg::duration_mp3(&stream);
                let input_duration = len as f64 / f64::from(fs.hz());
                assert!(
                    (duration - input_duration).abs() < 1e-3,
                    "ffprobe, {case}: {duration} s for {input_duration} s of input"
                );
            });
        }
    });
}

/// At constant bitrates whose frames are too short for the whole tag but
/// hold it without its table, in MPEG-1, at the lower sampling frequencies
/// and in MPEG-2.5, in one channel and two, with and without the error
/// check, the tag's frame keeps the stream's bitrate, and its flags leave
/// out the table:
///
/// - ffmpeg, mpg123 and LAME give the input exactly. Given an encoder delay
///   200 samples longer where the extension follows the quality, they skip
///   200 samples more, and so read the delays there and not where a tag
///   with its table has them.
/// - ffprobe gives the input's duration.
#[test]
fn decoders_read_the_tag_without_its_table() {
    use SamplingFrequency::*;
    let ms = Mode::JointStereo {
        intensity_stereo: false,
        ms_stereo: true,
    };
    let cases = [
        (Hz44100, 56, ms, false),
        (Hz48000, 48, Mode::SingleChannel, true),
        (Hz32000, 40, Mode::Stereo, false),
        (Hz22050, 48, ms, true),
        (Hz11025, 24, Mode::Stereo, false),
        (Hz8000, 8, Mode::SingleChannel, false),
    ];
    std::thread::scope(|scope| {
        for (fs, kbps, mode, crc_protected) in cases {
            scope.spawn(move || {
                let config = StreamConfig {
                    rate: StreamRate::Constant(Bitrate::from_kbps(fs.version(), kbps).unwrap()),
                    sampling_frequency: fs,
                    mode,
                    crc_protected,
                    flags: Flags::default(),
                };
                let case = format!("{fs:?}, {kbps} kbit/s, {mode:?}, error check {crc_protected}");
                let len = fs.hz() as usize * 3 / 5 + 123;
                let input = chirp(fs, len);
                let channels = mode.channels();
                let stream = match channels {
                    1 => encode_pcm_with_info_tag(&config, &[&input]),
                    _ => encode_pcm_with_info_tag(&config, &[&input, &input]),
                };
                let tag_len = info_tag::header(&config).unwrap().frame_len();
                // The bitrate_index of the tag's frame and of the next.
                assert_eq!(stream[2] >> 4, stream[tag_len + 2] >> 4, "{case}");
                let start = 4 + SideInfo::len_bytes(fs.version(), channels);
                assert_eq!(&stream[start..start + 4], b"Info", "{case}");
                assert_eq!(stream[start + 4..start + 8], [0, 0, 0, 0x0B], "{case}");
                // The extension, after the four bytes each of the tag ID,
                // the flags, the frame and byte counts and the quality.
                let extension = start + 20;
                assert_eq!(&stream[extension..extension + 9], b"LAME3.100", "{case}");

                let mut later = stream.clone();
                let delays = &mut later[extension + 21..extension + 24];
                let both = u32::from_be_bytes([0, delays[0], delays[1], delays[2]]) + (200 << 12);
                delays.copy_from_slice(&both.to_be_bytes()[1..]);
                for (name, decode) in [
                    ("ffmpeg", ffmpeg::decode_mp3 as fn(&[u8]) -> _),
                    ("mpg123", mpg123::decode_mp3),
                    ("LAME", lame::decode_mp3),
                ] {
                    let decoded = decode(&stream);
                    assert_eq!(decoded.diagnostics, "", "{name}, {case}");
                    let output = first_channel(&decoded.samples, channels);
                    assert_eq!(output.len(), len, "{name}, {case}");
                    if let Err(snrs) = lines_up(&input, &output, 0) {
                        panic!("{name}, {case}: {snrs}");
                    }
                    let output = first_channel(&decode(&later).samples, channels);
                    assert_eq!(output.len(), len - 200, "{name}, {case}, delay + 200");
                    if let Err(snrs) = lines_up(&input, &output, -200) {
                        panic!("{name}, {case}, delay + 200: {snrs}");
                    }
                }

                let duration = ffmpeg::duration_mp3(&stream);
                let input_duration = len as f64 / f64::from(fs.hz());
                assert!(
                    (duration - input_duration).abs() < 1e-3,
                    "ffprobe, {case}: {duration} s for {input_duration} s of input"
                );
            });
        }
    });
}

/// Seeking by the table, ffmpeg starts decoding less than three frames
/// after the sample it seeks to, the input's sample at the time asked for
/// with the encoder delay added, in a stream whose frames are small beside
/// the tag's, so that a table whose offsets left out the tag's frame sends
/// it to before that sample, as much as 449 samples, at 0.5 to 1.5 s. The
/// decoded output, untrimmed after a seek that is not exact, lags by
/// [`DELAY`] from wherever decoding starts, so it starts as many samples
/// after the input's sample at that time. The frames whose main data begins before
/// the frame decoding starts at decode as silence; at 8 kbit/s and 8 kHz a
/// frame of two channels holds 51 bytes of main data, so the bit
/// reservoir's 255 bytes reach back at most five frames, 2880 samples, and
/// the output is compared after them. (In one channel, the tag would leave
/// out its table, as the frames hold the rest of it.)
#[test]
fn ffmpeg_seeks_by_the_table() {
    let fs = SamplingFrequency::Hz8000;
    let config = StreamConfig {
        rate: StreamRate::Constant(Bitrate::from_kbps(fs.version(), 8).unwrap()),
        sampling_frequency: fs,
        mode: Mode::Stereo,
        crc_protected: false,
        flags: Flags::default(),
    };
    let input: Vec<f64> = chirp(fs, 5 * 8000).iter().map(|x| x / 30.0).collect();
    let stream = encode_pcm_with_info_tag(&config, &[&input, &input]);
    for from in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] {
        let decoded = ffmpeg::decode_mp3_seeking(&stream, from, 1.0);
        assert_eq!(decoded.diagnostics, "", "from {from} s");
        let output = first_channel(&decoded.samples, 2);
        // The input sample that the decoded output's sample 0 is, where its
        // samples from 4000 on line up best with the input.
        let target = (from * 8000.0) as usize;
        let start = (target - 3000..target + 3000)
            .min_by(|&a, &b| {
                let error = |k: usize| -> f64 {
                    (4000..5600)
                        .map(|t| (input[k + t] - f64::from(output[t])).powi(2))
                        .sum()
                };
                error(a).total_cmp(&error(b))
            })
            .unwrap();
        let late = start as isize - target as isize;
        assert!(
            (0..3 * 576).contains(&late),
            "from {from} s: decoding starts {late} samples after the sample sought"
        );
    }
}

/// ffmpeg applies the encoder delay and the padding when the tag's encoder
/// string starts with "LAME" or "Lav", and not otherwise: with the string
/// changed, and nothing else, it gives the input exactly where the string
/// starts so, as with chelys's own "LAME3.100", and the input lagging by
/// [`DELAY`] where it does not, as with "chelys" or "lame3.100". mpg123 and
/// LAME give the input exactly whatever the string.
#[test]
fn ffmpeg_applies_the_delays_for_some_encoders_only() {
    let fs = SamplingFrequency::Hz44100;
    let config = StreamConfig {
        rate: StreamRate::Constant(Bitrate::from_kbps(fs.version(), 128).unwrap()),
        sampling_frequency: fs,
        mode: Mode::SingleChannel,
        crc_protected: false,
        flags: Flags::default(),
    };
    let len = 30_000;
    let input = chirp(fs, len);
    let stream = encode_pcm_with_info_tag(&config, &[&input]);
    // The encoder string, after the header, 17 bytes of side information
    // and 120 of the Xing fields.
    let at = 4 + 17 + 120;
    assert_eq!(&stream[at..at + 9], b"LAME3.100");
    for (encoder, trimmed) in [
        (b"LAME3.100", true),
        (b"LAME3.90a", true),
        (b"LAME     ", true),
        (b"Lavc62.1 ", true),
        (b"Lavf62.1 ", true),
        (b"GOGO3.02b", false),
        (b"chelys   ", false),
        (b"lame3.100", false),
    ] {
        let mut stream = stream.clone();
        stream[at..at + 9].copy_from_slice(encoder);
        let name = String::from_utf8_lossy(encoder);
        for (decoder, decode) in [
            ("mpg123", mpg123::decode_mp3 as fn(&[u8]) -> _),
            ("LAME", lame::decode_mp3),
        ] {
            let output = decode(&stream).samples;
            assert_eq!(output.len(), len, "{decoder}, {name}");
            lines_up(&input, &output, 0).unwrap_or_else(|snrs| panic!("{decoder}, {name}: {snrs}"));
        }
        let output = ffmpeg::decode_mp3(&stream).samples;
        if trimmed {
            assert_eq!(output.len(), len, "{name}");
            lines_up(&input, &output, 0).unwrap_or_else(|snrs| panic!("{name}: {snrs}"));
        } else {
            assert_eq!(output.len(), (len + DELAY).div_ceil(1152) * 1152, "{name}");
            lines_up(&input, &output, DELAY as isize)
                .unwrap_or_else(|snrs| panic!("{name}: {snrs}"));
        }
    }
}

/// The CRC of the `crc_check` word's register (ISO/IEC 11172-3, clause
/// 2.4.3.1) from the all-zero state, each byte most significant bit first,
/// as chelys computed the tag's CRC before.
fn crc_most_significant_bit_first(bytes: &[u8]) -> u16 {
    bytes.iter().fold(0, |register, &byte| {
        (0..8).rev().fold(register, |register: u16, shift| {
            let feedback = u16::from((byte >> shift) & 1) ^ (register >> 15);
            (register << 1) ^ (feedback * 0x8005)
        })
    })
}

/// ffprobe gives the tag's encoder string as the stream's encoder only
/// where the tag's CRC checks out. It gives chelys's "LAME3.100" in MPEG-1,
/// at the lower sampling frequencies and in MPEG-2.5, in one channel and
/// two, with the tag's table and without it, and with and without the
/// error check; and none with one bit flipped in the tag's CRC or in the
/// bytes before it, from the frame's header on, or with the CRC computed
/// most significant bit first, as `crc_check`'s is. A bit flipped after
/// the CRC leaves the encoder string.
#[test]
fn ffmpeg_checks_the_tag_crc() {
    use SamplingFrequency::*;
    let at = |fs: SamplingFrequency, kbps| Bitrate::from_kbps(fs.version(), kbps).unwrap();
    let ms = Mode::JointStereo {
        intensity_stereo: false,
        ms_stereo: true,
    };
    let cases = [
        (Hz44100, StreamRate::Constant(at(Hz44100, 128)), ms, false),
        (
            Hz48000,
            StreamRate::Constant(at(Hz48000, 56)),
            Mode::Stereo,
            true,
        ),
        (
            Hz32000,
            StreamRate::Variable(VariableRate {
                lowest: at(Hz32000, 32),
                highest: at(Hz32000, 320),
                target: VariableTarget::Noise {
                    noise_offset_db: 0.0,
                },
            }),
            Mode::SingleChannel,
            false,
        ),
        (
            Hz22050,
            StreamRate::Mean(MeanRate::new(Hz22050.version(), 50_000).unwrap()),
            ms,
            true,
        ),
        (
            Hz24000,
            StreamRate::Constant(at(Hz24000, 8)),
            Mode::SingleChannel,
            false,
        ),
        (
            Hz11025,
            StreamRate::Constant(at(Hz11025, 24)),
            Mode::Stereo,
            false,
        ),
        (
            Hz8000,
            StreamRate::Constant(at(Hz8000, 8)),
            Mode::SingleChannel,
            true,
        ),
    ];
    std::thread::scope(|scope| {
        for (fs, rate, mode, crc_protected) in cases {
            scope.spawn(move || {
                let config = StreamConfig {
                    rate,
                    sampling_frequency: fs,
                    mode,
                    crc_protected,
                    flags: Flags::default(),
                };
                let case = format!("{fs:?}, {rate:?}, {mode:?}, error check {crc_protected}");
                let input = chirp(fs, fs.hz() as usize / 2);
                let stream = match mode.channels() {
                    1 => encode_pcm_with_info_tag(&config, &[&input]),
                    _ => encode_pcm_with_info_tag(&config, &[&input, &input]),
                };
                // The tag's CRC, 34 bytes into the extension, after the
                // first 190 bytes of the dump's frame.
                let start = 4 + SideInfo::len_bytes(fs.version(), mode.channels());
                let extension = start
                    + match &stream[start + 4..start + 8] {
                        [0, 0, 0, 0x0F] => 120,
                        [0, 0, 0, 0x0B] => 20,
                        flags => panic!("{case}: flags {flags:?}"),
                    };
                assert_eq!(&stream[extension..extension + 9], b"LAME3.100", "{case}");
                let crc = extension + 34;
                let encoder = ffmpeg::encoder_mp3(&stream);
                assert_eq!(encoder.as_deref(), Some("LAME3.100"), "{case}");

                // A bit flipped in the CRC, or in the bytes it covers: the
                // header's original bit, the side information and the byte
                // before the CRC.
                for (at, bit) in [(crc + 1, 1), (3, 0x04), (4, 0x80), (crc - 1, 1)] {
                    let mut flipped = stream.clone();
                    flipped[at] ^= bit;
                    let encoder = ffmpeg::encoder_mp3(&flipped);
                    assert_eq!(encoder, None, "{case}, bit {bit:#x} of byte {at} flipped");
                }
                // And still the encoder string with a bit flipped after it.
                let mut after = stream.clone();
                after[crc + 2] ^= 1;
                let encoder = ffmpeg::encoder_mp3(&after);
                assert_eq!(
                    encoder.as_deref(),
                    Some("LAME3.100"),
                    "{case}, after the CRC"
                );
                let mut msb_first = stream.clone();
                let msb = crc_most_significant_bit_first(&stream[..crc]);
                assert_ne!(stream[crc..crc + 2], msb.to_be_bytes(), "{case}");
                msb_first[crc..crc + 2].copy_from_slice(&msb.to_be_bytes());
                let encoder = ffmpeg::encoder_mp3(&msb_first);
                assert_eq!(encoder, None, "{case}, most significant bit first");
            });
        }
    });
}

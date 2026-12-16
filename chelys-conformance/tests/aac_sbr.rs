// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! AAC-LC with SBR (ISO/IEC 14496-3, 4.6.18), in ADTS, signalled
//! implicitly, decoded by ffmpeg and FAAD2 as black boxes: without
//! complaint, at twice the core's sampling frequency, the input a fixed
//! delay late, and the band SBR reconstructs at the original's energies,
//! in time with it.

use std::f64::consts::{PI, TAU};

use chelys_aac::Framing;
use chelys_aac::internals::channel_configuration::ChannelConfiguration;
use chelys_aac::internals::rate::Control;
use chelys_aac::internals::raw_data_block::decoder::{adts_frame, raw_data_block};
use chelys_aac::internals::sampling_frequency::SamplingFrequency;
use chelys_aac::internals::sbr::bitstream::{ElementData, Header};
use chelys_aac::internals::sbr::decoder::{extension_payload, values};
use chelys_aac::internals::sbr::envelope::time_reference;
use chelys_aac::internals::sbr::frequency::{BandParameters, BandTables};
use chelys_aac::internals::sbr::stream::{DECODER_DELAY, DELAY, SbrStreamEncoder, default_header};
use chelys_aac::internals::{FRAME_SAMPLES, StreamConfig};
use chelys_conformance::{Decoded, faad, ffmpeg};

/// A header whose SBR range starts near `crossover` Hz and reaches as high
/// as the requirements of 4.6.18.3.6 let it, at `fs_sbr`.
fn header(fs_sbr: u32, crossover: f64) -> (Header, BandTables) {
    let subband = f64::from(fs_sbr) / 128.0;
    let params = |start_freq, stop_freq| BandParameters {
        start_freq,
        stop_freq,
        freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
        alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
        xover_band: 0,
        noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
    };
    let start = (0..16)
        .filter(|&s| BandTables::new(fs_sbr, params(s, 0)).is_ok())
        .min_by_key(|&s| {
            let t = BandTables::new(fs_sbr, params(s, 0)).unwrap();
            ((t.kx() as f64 * subband - crossover).abs()) as u64
        })
        .expect("a start");
    let stop = (0..14)
        .rev()
        .find(|&s| BandTables::new(fs_sbr, params(start, s)).is_ok())
        .expect("a stop");
    let bands = params(start, stop);
    (
        Header::new(bands, false),
        BandTables::new(fs_sbr, bands).unwrap(),
    )
}

fn noise(len: usize, seed: u32) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9) ^ 0x1234_5678;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state) / f64::from(u32::MAX) * 2.0 - 1.0
        })
        .collect()
}

/// Two tones, steady noise, and bursts of noise of 50 ms every 200 ms,
/// starting `shift` samples into the pattern, at `fs`.
fn signal(fs: u32, seconds: f64, seed: u32, shift: usize) -> Vec<f64> {
    let fs = f64::from(fs);
    let len = (fs * seconds) as usize;
    let white = noise(len, seed);
    let period = (0.2 * fs) as usize;
    (0..len)
        .map(|t| {
            let s = t as f64 / fs;
            let burst = if (t + shift) % period < period / 4 {
                0.25
            } else {
                0.0
            };
            0.2 * (TAU * 440.0 * s).sin()
                + 0.05 * (TAU * 2500.0 * s).sin()
                + (0.03 + burst) * white[t]
        })
        .collect()
}

/// The core's sampling frequency for an SBR tool at `fs`.
fn core(fs: u32) -> SamplingFrequency {
    SamplingFrequency::from_hz(fs / 2).expect("a core sampling frequency")
}

/// A stream in ADTS of `channels` at `fs`, the core at `bits_per_second`.
fn encode(channels: &[Vec<f64>], fs: u32, bits_per_second: u32, header: Header) -> Vec<u8> {
    let config = StreamConfig {
        sampling_frequency: core(fs),
        channel_configuration: match channels.len() {
            1 => ChannelConfiguration::Mono,
            _ => ChannelConfiguration::Stereo,
        },
        bits_per_second,
        control: Control::Constant,
        framing: Framing::Adts,
        flags: Default::default(),
        crc_protected: false,
        noise_substitution: false,
        sbr_core: false,
    };
    let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
    let mut stream = Vec::new();
    let channels: Vec<&[f64]> = channels.iter().map(Vec::as_slice).collect();
    encoder.encode(&channels, &mut stream);
    encoder.finish(&mut stream);
    stream
}

/// The stream's `adts_frame()`s, each apart.
fn frames(stream: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    let mut rest = stream;
    while !rest.is_empty() {
        let len = adts_frame(rest).aac_frame_length;
        frames.push(&rest[..len]);
        rest = &rest[len..];
    }
    frames
}

/// Channel `c` of interleaved `samples` of `channels`.
fn channel(samples: &[f32], channels: usize, c: usize) -> Vec<f64> {
    samples
        .chunks_exact(channels)
        .map(|s| f64::from(s[c]))
        .collect()
}

/// The lag, from 0 to `max`, at which `decoded` best matches `original`.
fn lag(original: &[f64], decoded: &[f64], max: usize) -> usize {
    let n = original.len().min(decoded.len().saturating_sub(max));
    (0..=max)
        .max_by(|&a, &b| {
            let c = |lag: usize| -> f64 { (0..n).map(|t| original[t] * decoded[t + lag]).sum() };
            c(a).total_cmp(&c(b))
        })
        .unwrap()
}

/// An in-place radix-2 FFT of `re` and `im`.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((angle * k as f64).cos(), (angle * k as f64).sin());
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len *= 2;
    }
}

/// The energy in dB of each band of `bands` (in Hz) of each block of 2048
/// samples of `x` at `fs`, windowed.
fn band_energies(x: &[f64], fs: u32, bands: &[(f64, f64)]) -> Vec<Vec<f64>> {
    const N: usize = 2048;
    let window: Vec<f64> = (0..N)
        .map(|n| (PI * (n as f64 + 0.5) / N as f64).sin().powi(2))
        .collect();
    x.chunks_exact(N)
        .map(|block| {
            let mut re: Vec<f64> = block.iter().zip(&window).map(|(x, w)| x * w).collect();
            let mut im = vec![0.0; N];
            fft(&mut re, &mut im);
            bands
                .iter()
                .map(|&(lo, hi)| {
                    let line = |hz: f64| (hz * N as f64 / f64::from(fs)) as usize;
                    let e: f64 = (line(lo)..line(hi))
                        .map(|k| re[k] * re[k] + im[k] * im[k])
                        .sum();
                    10.0 * (e + 1e-9).log10()
                })
                .collect()
        })
        .collect()
}

/// The bands, in Hz, of the SBR range of `bands` at `fs`, split in three
/// of about equal width, a subband in from each edge.
fn sbr_bands(bands: &BandTables, fs: u32) -> Vec<(f64, f64)> {
    let subband = f64::from(fs) / 128.0;
    let (lo, hi) = (
        (bands.kx() + 1) as f64 * subband,
        (bands.kx() + bands.m() - 1) as f64 * subband,
    );
    let step = (hi - lo) / 3.0;
    (0..3)
        .map(|i| (lo + i as f64 * step, lo + (i + 1) as f64 * step))
        .collect()
}

/// Checks a decoded channel against the original: the input [`DELAY`]
/// late; and, in each band of the SBR range, in the blocks where the
/// original is within 40 dB of its loudest, the energies at the original's
/// level within 2.5 dB on average, and following it, the differences
/// spread by less than 2 dB about that average.
fn check_channel(original: &[f64], decoded: &[f64], fs: u32, bands: &BandTables, what: &str) {
    assert_eq!(
        lag(original, decoded, DELAY + 200),
        DELAY,
        "{what}: the delay"
    );
    let decoded = &decoded[DELAY..DELAY + original.len()];
    let edges = sbr_bands(bands, fs);
    let (o, d) = (
        band_energies(original, fs, &edges),
        band_energies(decoded, fs, &edges),
    );
    for b in 0..edges.len() {
        let loudest = o.iter().map(|e| e[b]).fold(f64::MIN, f64::max);
        let errors: Vec<f64> = (o.iter().zip(&d))
            .filter(|(o, _)| o[b] > loudest - 40.0)
            .map(|(o, d)| d[b] - o[b])
            .collect();
        let n = errors.len() as f64;
        let mean = errors.iter().sum::<f64>() / n;
        let spread = (errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / n).sqrt();
        assert!(
            mean.abs() < 2.5 && spread < 2.0,
            "{what}: band {:?} Hz off by {mean:.2} dB on average, spread by {spread:.2} dB",
            edges[b]
        );
    }
}

/// The cases: each SBR sampling frequency, mono and stereo, with the
/// core's bitrate.
fn cases() -> Vec<(u32, usize, u32)> {
    let mut cases = Vec::new();
    for fs in [32_000, 44_100, 48_000] {
        cases.push((fs, 1, 24_000));
        cases.push((fs, 2, 48_000));
    }
    cases
}

/// A stream and what it was encoded from.
struct Encoded {
    fs: u32,
    input: Vec<Vec<f64>>,
    bands: BandTables,
    stream: Vec<u8>,
}

/// Streams of every case, the input given in full, then one sample later,
/// so that it starts on an odd sample too.
fn streams() -> Vec<Encoded> {
    let mut streams = Vec::new();
    for (fs, channels, bits) in cases() {
        let (header, bands) = header(fs, 0.12 * f64::from(fs));
        for late in [0, 1] {
            let input: Vec<Vec<f64>> = (0..channels)
                .map(|c| {
                    let mut x = vec![0.0; late];
                    x.extend(signal(fs, 2.0, 1 + c as u32, 2000 * c));
                    x
                })
                .collect();
            let stream = encode(&input, fs, bits, header);
            let bands = bands.clone();
            streams.push(Encoded {
                fs,
                input,
                bands,
                stream,
            });
        }
    }
    streams
}

/// Checks a decoder's output of every stream.
fn decodes(decode: fn(&[u8]) -> (Decoded, u32, usize), name: &str) {
    for Encoded {
        fs,
        input,
        bands,
        stream,
    } in streams()
    {
        let (decoded, rate, channels) = decode(&stream);
        let what = format!("{name}, {fs} Hz, {} channels", input.len());
        assert_eq!(decoded.diagnostics, "", "{what}");
        assert_eq!(rate, fs, "{what}: the sampling frequency");
        let frames = frames(&stream).len();
        assert_eq!(
            decoded.samples.len(),
            channels * 2 * FRAME_SAMPLES * frames,
            "{what}"
        );
        for (c, original) in input.iter().enumerate() {
            let decoded = channel(&decoded.samples, channels, c);
            check_channel(
                original,
                &decoded,
                fs,
                &bands,
                &format!("{what}, channel {c}"),
            );
        }
        if input.len() == 1 && channels == 2 {
            // A mono stream decoded to two channels: the same in both.
            let (left, right) = (
                channel(&decoded.samples, 2, 0),
                channel(&decoded.samples, 2, 1),
            );
            assert_eq!(left, right, "{what}");
        }
    }
}

fn ffmpeg_decode(stream: &[u8]) -> (Decoded, u32, usize) {
    let (info, _) = ffmpeg::probe_aac(stream);
    (ffmpeg::decode_aac(stream), info.sample_rate, info.channels)
}

fn faad_decode(stream: &[u8]) -> (Decoded, u32, usize) {
    let channels = adts_frame(stream).channel_configuration as usize;
    (
        faad::decode_aac(stream),
        faad::sample_rate(stream),
        channels,
    )
}

#[test]
fn ffmpeg_decodes_sbr_at_twice_the_core_rate_in_time() {
    decodes(ffmpeg_decode, "ffmpeg");
}

#[test]
fn faad_decodes_sbr_at_twice_the_core_rate_in_time() {
    decodes(faad_decode, "faad");
}

/// A stereo stream with payloads of 15 bytes or more, whose fill
/// elements' length takes `esc_count`, decodes as the others do.
#[test]
fn ffmpeg_and_faad_read_the_escaped_length_of_sbr_payloads() {
    let fs = 44_100;
    let (header, bands) = header(fs, 0.12 * f64::from(fs));
    // Channels whose bursts differ in time, which coupling does not pay
    // for.
    let input = vec![signal(fs, 2.0, 1, 0), signal(fs, 2.0, 2, 4410)];
    let stream = encode(&input, fs, 64_000, header);
    let escaped = frames(&stream)
        .iter()
        .filter(|frame| {
            let block = raw_data_block(adts_frame(frame).raw_data_block, core(fs));
            block.fills[0].payload.len() >= 15
        })
        .count();
    assert!(
        escaped > 10,
        "{escaped} frames with payloads of 15 bytes or more"
    );
    for (name, decode) in [
        ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
        ("faad", faad_decode),
    ] {
        let (decoded, _, channels) = decode(&stream);
        assert_eq!(decoded.diagnostics, "", "{name}");
        for (c, original) in input.iter().enumerate() {
            let decoded = channel(&decoded.samples, channels, c);
            check_channel(
                original,
                &decoded,
                fs,
                &bands,
                &format!("{name}, channel {c}"),
            );
        }
    }
}

/// The energy in dB of `x`.
fn energy_db(x: &[f64]) -> f64 {
    10.0 * (x.iter().map(|x| x * x).sum::<f64>() + 1e-12).log10()
}

/// The end of the input is decoded: inputs whose last sample, [`DELAY`]
/// late, leaves the decoded output's last frame [`DECODER_DELAY`] samples
/// past it, and one sample longer, which takes a frame more, each ending
/// in a burst of a tone within the core's band, decode with the burst at
/// its level, in place, the samples before it quiet.
/// A frame lost at the end, or the samples past the last whole block of
/// the input, would leave silence there.
#[test]
fn ffmpeg_and_faad_decode_the_end_of_the_input() {
    let fs = 44_100;
    let (header, _) = header(fs, 0.12 * f64::from(fs));
    let output_frames = 24;
    let fits = output_frames * 2 * FRAME_SAMPLES - DELAY - DECODER_DELAY;
    let tail = 300;
    for (len, expected_frames) in [(fits, output_frames), (fits + 1, output_frames + 1)] {
        let quiet = noise(len, 3);
        let input: Vec<f64> = (0..len)
            .map(|t| {
                if t >= len - tail {
                    0.3 * (TAU * 1000.0 * t as f64 / f64::from(fs)).sin()
                } else {
                    0.01 * quiet[t]
                }
            })
            .collect();
        let stream = encode(std::slice::from_ref(&input), fs, 24_000, header);
        assert_eq!(frames(&stream).len(), expected_frames, "{len} samples");
        let original = energy_db(&input[len - tail..]);
        for (name, decode) in [
            ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
            ("faad", faad_decode),
        ] {
            let (decoded, _, channels) = decode(&stream);
            assert_eq!(decoded.diagnostics, "", "{name}, {len} samples");
            let decoded = channel(&decoded.samples, channels, 0);
            assert_eq!(decoded.len(), 2 * FRAME_SAMPLES * expected_frames);
            let end = &decoded[DELAY + len - tail..DELAY + len];
            let difference = energy_db(end) - original;
            assert!(
                difference.abs() < 1.5,
                "{name}, {len} samples: the end {difference:.2} dB off"
            );
            // The samples before it are quiet, as the input's are (32 dB
            // below the burst; decoded, 29 dB): the burst is in place.
            let before = &decoded[DELAY + len - 2 * tail..DELAY + len - tail];
            let below = original - energy_db(before);
            assert!(
                below > 20.0,
                "{name}, {len} samples: the samples before the end only {below:.2} dB below it"
            );
        }
    }
}

/// A pair coded with envelopes in steps of 3.0 dB, its channels' grids
/// made to agree on `bs_amp_res` where one is steady and the other has
/// bursts, decodes as the others do.
#[test]
fn ffmpeg_and_faad_decode_a_pair_in_steps_of_3_db() {
    let fs = 44_100;
    let (header, bands) = header(fs, 0.12 * f64::from(fs));
    let header = Header {
        amp_res: true,
        ..header
    };
    let len = 2 * fs as usize;
    let steady: Vec<f64> = noise(len, 4).iter().map(|x| 0.1 * x).collect();
    let input = vec![steady, signal(fs, 2.0, 5, 0)];
    let stream = encode(&input, fs, 64_000, header);
    for (name, decode) in [
        ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
        ("faad", faad_decode),
    ] {
        let (decoded, _, channels) = decode(&stream);
        assert_eq!(decoded.diagnostics, "", "{name}");
        for (c, original) in input.iter().enumerate() {
            let decoded = channel(&decoded.samples, channels, c);
            check_channel(
                original,
                &decoded,
                fs,
                &bands,
                &format!("{name}, channel {c}"),
            );
        }
    }
}

/// The power spectrum of `x` from sample `from`, of 65536 samples,
/// windowed.
fn spectrum(x: &[f64], from: usize) -> Vec<f64> {
    const N: usize = 1 << 16;
    let mut re: Vec<f64> = (0..N)
        .map(|n| x[from + n] * (PI * (n as f64 + 0.5) / N as f64).sin().powi(2))
        .collect();
    let mut im = vec![0.0; N];
    fft(&mut re, &mut im);
    (0..N / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
}

/// A steady tone in the SBR range, at the middle of a band of high
/// resolution, that the patched low band lacks, is sent as a sinusoid
/// (4.6.18.7.2): it decodes at the centre of that band's middle subband,
/// at the original's level, and is the strongest component within two
/// subbands of it.
#[test]
fn ffmpeg_and_faad_decode_a_missing_tone_at_its_level() {
    let fs = 44_100;
    let (header, bands) = header(fs, 0.12 * f64::from(fs));
    let band = (0..bands.n_high())
        .rev()
        .find(|&i| bands.high[i + 1] - bands.high[i] >= 3)
        .expect("a band of 3 subbands or more");
    let middle = (bands.high[band] + bands.high[band + 1]) / 2;
    let subband = f64::from(fs) / 128.0;
    let hz = (middle as f64 + 0.5) * subband;
    let len = 3 * fs as usize;
    let quiet = noise(len, 6);
    let input: Vec<f64> = (0..len)
        .map(|t| {
            let s = t as f64 / f64::from(fs);
            0.2 * (TAU * 1000.0 * s).sin() + 0.1 * (TAU * hz * s).sin() + 0.015 * quiet[t]
        })
        .collect();
    let stream = encode(std::slice::from_ref(&input), fs, 32_000, header);
    let from = fs as usize / 2;
    let original = spectrum(&input, from);
    let line = |hz: f64| (hz * 65536.0 / f64::from(fs)).round() as usize;
    let near = line(hz - 2.0 * subband)..line(hz + 2.0 * subband);
    let peak = |s: &[f64]| near.clone().max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
    for (name, decode) in [
        ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
        ("faad", faad_decode),
    ] {
        let (decoded, _, channels) = decode(&stream);
        assert_eq!(decoded.diagnostics, "", "{name}");
        let decoded = channel(&decoded.samples, channels, 0);
        let s = spectrum(&decoded, DELAY + from);
        let at = peak(&s);
        assert!(
            at.abs_diff(line(hz)) <= 1,
            "{name}: the peak at line {at}, not {}",
            line(hz)
        );
        let level = 10.0 * (s[at] / original[peak(&original)]).log10();
        assert!(level.abs() < 1.5, "{name}: the tone {level:.2} dB off");
    }
}

/// The configuration of a core at `bits_per_second` of `channels` at
/// half `fs`, with perceptual noise substitution where `noise`, and the
/// header and tables SBR has with it by default.
fn by_default(
    fs: u32,
    channels: usize,
    bits_per_second: u32,
    noise: bool,
) -> (StreamConfig, Header, BandTables) {
    let config = StreamConfig {
        sampling_frequency: core(fs),
        channel_configuration: match channels {
            1 => ChannelConfiguration::Mono,
            _ => ChannelConfiguration::Stereo,
        },
        bits_per_second,
        control: Control::Constant,
        framing: Framing::Adts,
        flags: Default::default(),
        crc_protected: false,
        noise_substitution: noise,
        sbr_core: false,
    };
    let header = default_header(&config).expect("a default header");
    let bands = BandTables::new(fs, header.bands).unwrap();
    (config, header, bands)
}

/// A steady tone just below `kx`, in the core, or just above `k2`, beyond
/// the SBR range, leaks into the range's edge band, whose middle, where a
/// sinusoid would be added, lies within a subband of its edge: decoded,
/// there is nothing at the centre of that middle subband within 20 dB of
/// the tone (29 dB below it at the least, with what the tone leaks into
/// the band patched up there), where a sinusoid added would decode some
/// 8 dB below it.
#[test]
fn ffmpeg_and_faad_decode_no_sinusoid_for_a_tone_beside_the_sbr_range() {
    let cases = [
        (44_100, 2, 48_000, true),
        (44_100, 1, 24_000, false),
        (48_000, 2, 48_000, true),
        (48_000, 1, 32_000, true),
    ];
    let mut edges = 0;
    for (fs, channels, bits_per_second, noise_substitution) in cases {
        let (config, header, bands) = by_default(fs, channels, bits_per_second, noise_substitution);
        let (kx, top) = (bands.kx(), bands.n_high() - 1);
        let k2 = bands.high[top + 1];
        let middle = |i: usize| (bands.high[i] + bands.high[i + 1]) / 2;
        let mut tones = Vec::new();
        if middle(0) - kx <= 1 {
            tones.push((kx as f64 - 0.15, middle(0)));
        }
        if k2 - 1 - middle(top) <= 1 {
            tones.push((k2 as f64 + 0.15, middle(top)));
        }
        let subband = f64::from(fs) / 128.0;
        for (at, sinusoid) in tones {
            edges += 1;
            let hz = at * subband;
            let len = 3 * fs as usize;
            let quiet = noise(len, 7);
            let input: Vec<f64> = (0..len)
                .map(|t| 0.3 * (TAU * hz * t as f64 / f64::from(fs)).sin() + 0.005 * quiet[t])
                .collect();
            let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
            let mut stream = Vec::new();
            encoder.encode(&vec![&input[..]; channels], &mut stream);
            encoder.finish(&mut stream);
            let line = |hz: f64| (hz * 65536.0 / f64::from(fs)).round() as usize;
            // The decoder adds its sinusoid at the centre of the middle
            // subband; the patched copies of the tone lie elsewhere.
            let centre = (sinusoid as f64 + 0.5) * subband;
            let near = line(centre - 4.0)..line(centre + 4.0);
            let peak =
                |s: &[f64], lines: std::ops::Range<usize>| lines.map(|k| s[k]).fold(0.0, f64::max);
            let from = fs as usize / 2;
            let tone = peak(&spectrum(&input, from), line(hz - 2.0)..line(hz + 2.0));
            let context = format!("{fs} Hz, {channels} channels, a tone at subband {at}");
            for (name, decode) in [
                ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
                ("faad", faad_decode),
            ] {
                let (decoded, _, decoded_channels) = decode(&stream);
                assert_eq!(decoded.diagnostics, "", "{name}, {context}");
                for c in 0..channels {
                    let decoded = channel(&decoded.samples, decoded_channels, c);
                    let s = spectrum(&decoded, DELAY + from);
                    let below = 10.0 * (tone / peak(&s, near.clone())).log10();
                    assert!(
                        below > 20.0,
                        "{name}, {context}, channel {c}: the centre of subband {sinusoid} only {below:.1} dB below the tone"
                    );
                }
            }
        }
    }
    assert!(edges >= 4, "{edges} edges");
}

/// A steady tone alone in the SBR range, at the middle of a band of high
/// resolution, over a silent core, which the patched low band therefore
/// lacks, is sent as a sinusoid: it decodes at its level, as it does over
/// a core that is not silent.
#[test]
fn ffmpeg_and_faad_decode_a_tone_over_a_silent_core_at_its_level() {
    for (fs, channels, bits_per_second) in [(44_100, 2, 48_000), (48_000, 1, 32_000)] {
        let (config, header, bands) = by_default(fs, channels, bits_per_second, true);
        let subband = f64::from(fs) / 128.0;
        let n_high = bands.n_high();
        for band in [1, n_high / 2, n_high - 2] {
            let middle = (bands.high[band] + bands.high[band + 1]) / 2;
            let hz = (middle as f64 + 0.5) * subband;
            let len = 3 * fs as usize;
            let input: Vec<f64> = (0..len)
                .map(|t| 0.25 * (TAU * hz * t as f64 / f64::from(fs)).sin())
                .collect();
            let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
            let mut stream = Vec::new();
            encoder.encode(&vec![&input[..]; channels], &mut stream);
            encoder.finish(&mut stream);
            let from = fs as usize / 2;
            let line = |hz: f64| (hz * 65536.0 / f64::from(fs)).round() as usize;
            let near = line(hz - 4.0)..line(hz + 4.0);
            let peak = |s: &[f64]| near.clone().map(|k| s[k]).fold(0.0, f64::max);
            let original = peak(&spectrum(&input, from));
            let context = format!("{fs} Hz, {channels} channels, {hz:.0} Hz");
            for (name, decode) in [
                ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
                ("faad", faad_decode),
            ] {
                let (decoded, _, decoded_channels) = decode(&stream);
                assert_eq!(decoded.diagnostics, "", "{name}, {context}");
                for c in 0..channels {
                    let decoded = channel(&decoded.samples, decoded_channels, c);
                    let s = spectrum(&decoded, DELAY + from);
                    let level = 10.0 * (peak(&s) / original).log10();
                    assert!(
                        level.abs() < 1.5,
                        "{name}, {context}, channel {c}: the tone {level:.2} dB off"
                    );
                }
            }
        }
    }
}

/// Harmonics of one tone, several to some of the envelopes' bands, decode at
/// about their level: none is lost to a sinusoid added for its neighbour, to
/// whose band the decoder adds nothing else: in the default bands, and in
/// others in which a neighbour would be lost so. A sinusoid lies up to one
/// and a half subbands from its harmonic, within half the fundamental of the
/// default bands' series.
#[test]
fn ffmpeg_and_faad_decode_the_harmonics_beside_a_missing_tone() {
    for (fs, bits_per_second, fundamental, bands) in [
        (48_000, 64_000, 1333.0, None),
        (48_000, 64_000, 1333.0, Some((12, 10, 2))),
        (44_100, 48_000, 1200.0, None),
        (44_100, 48_000, 900.0, Some((11, 11, 3))),
    ] {
        let (config, mut header, _) = by_default(fs, 2, bits_per_second, true);
        if let Some((start_freq, stop_freq, freq_scale)) = bands {
            header.bands.start_freq = start_freq;
            header.bands.stop_freq = stop_freq;
            header.bands.freq_scale = freq_scale;
        }
        let len = 3 * fs as usize;
        let quiet = noise(len, 3);
        let input: Vec<f64> = (0..len)
            .map(|t| {
                let phase = TAU * fundamental * t as f64 / f64::from(fs);
                let harmonics = (1..)
                    .take_while(|&h| f64::from(h) * fundamental < 17_500.0)
                    .map(|h| 0.2 / f64::from(h).sqrt() * (f64::from(h) * phase).sin());
                0.5 * harmonics.sum::<f64>() + 0.001 * quiet[t]
            })
            .collect();
        let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
        let mut stream = Vec::new();
        encoder.encode(&[&input[..], &input], &mut stream);
        encoder.finish(&mut stream);
        let from = fs as usize / 2;
        let line = |hz: f64| (hz * 65536.0 / f64::from(fs)).round() as usize;
        // What lies nearer to a harmonic than to another.
        let near = |s: &[f64], hz: f64| {
            let reach = fundamental / 2.0;
            s[line(hz - reach)..line(hz + reach)].iter().sum::<f64>()
        };
        let original = spectrum(&input, from);
        for (name, decode) in [
            ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
            ("faad", faad_decode),
        ] {
            let (decoded, _, channels) = decode(&stream);
            assert_eq!(decoded.diagnostics, "", "{name}");
            let s = spectrum(&channel(&decoded.samples, channels, 0), DELAY + from);
            for hz in (1..)
                .map(|h| f64::from(h) * fundamental)
                .skip_while(|&hz| hz < 9000.0)
                .take_while(|&hz| hz < 16_000.0)
            {
                let level = 10.0 * (near(&s, hz) / near(&original, hz)).log10();
                assert!(
                    level.abs() < 10.0,
                    "{name}, {fs} Hz, bands {bands:?}, {hz} Hz: {level:.1} dB"
                );
            }
        }
    }
}

/// Lone tones just above a low crossover, less than a third of a subband
/// apart, decode at about their level at the lowest rate graded, where SBR's
/// first two bands of low resolution are of 2 and 3 subbands, which a tone and
/// what it leaks into fill.
#[test]
fn ffmpeg_decodes_lone_tones_near_a_low_crossover_at_their_level() {
    let fs = 44_100;
    let (config, header, bands) = by_default(fs, 2, 32_000, true);
    let subband = f64::from(fs) / 128.0;
    assert!(bands.low[2] - bands.low[0] <= 5, "{:?}", bands.low);
    let narrow = bands.low[2] as f64 * subband;
    let above = |s: &[f64]| {
        s[(3000.0 * 65536.0 / f64::from(fs)) as usize..]
            .iter()
            .sum::<f64>()
    };
    let mut hz = bands.kx() as f64 * subband;
    while hz < narrow {
        let len = 2 * fs as usize;
        let input: Vec<f64> = (0..len + 4096)
            .map(|t| 0.1 * (TAU * hz * t as f64 / f64::from(fs)).sin())
            .collect();
        let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
        let mut stream = Vec::new();
        encoder.encode(&[&input[..], &input], &mut stream);
        encoder.finish(&mut stream);
        let (decoded, _, channels) = ffmpeg_decode(&stream);
        assert_eq!(decoded.diagnostics, "");
        let decoded = spectrum(&channel(&decoded.samples, channels, 0), DELAY + 16_384);
        let level = 10.0 * (above(&decoded) / above(&spectrum(&input, 16_384))).log10();
        assert!(level.abs() < 5.0, "{hz:.0} Hz: {level:.1} dB");
        hz += 103.0;
    }
}

/// Noise beside a tone sent as a sinusoid, in the envelope band whose patch
/// the decoder turns down for it, decodes at about its level.
#[test]
fn ffmpeg_and_faad_decode_the_noise_beside_a_missing_tone() {
    let fs = 44_100;
    let (config, header, _) = by_default(fs, 2, 48_000, true);
    let len = 3 * fs as usize;
    let white = noise(len, 4);
    let input: Vec<f64> = (0..len)
        .map(|t| 0.1 * (TAU * 10_500.0 * t as f64 / f64::from(fs)).sin() + 0.05 * white[t])
        .collect();
    let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
    let mut stream = Vec::new();
    encoder.encode(&[&input[..], &input], &mut stream);
    encoder.finish(&mut stream);
    let from = fs as usize / 2;
    let line = |hz: f64| (hz * 65536.0 / f64::from(fs)).round() as usize;
    let beside = |s: &[f64]| s[line(11_000.0)..line(12_000.0)].iter().sum::<f64>();
    let original = beside(&spectrum(&input, from));
    for (name, decode) in [
        ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
        ("faad", faad_decode),
    ] {
        let (decoded, _, channels) = decode(&stream);
        assert_eq!(decoded.diagnostics, "", "{name}");
        let s = spectrum(&channel(&decoded.samples, channels, 0), DELAY + from);
        let level = 10.0 * (beside(&s) / original).log10();
        assert!(level.abs() < 5.0, "{name}: the noise {level:.1} dB off");
    }
}

/// Steady tones in the core beside clicks, whose frames are coded with short
/// windows, grouped, keep their level: the lines the core leaves to SBR are
/// left out of each window, not of the order the lines are sent in, where
/// those in mid-spectrum would be lost.
#[test]
fn ffmpeg_and_faad_decode_a_tone_beside_clicks_at_its_level() {
    for (fs, bits_per_second) in [(44_100, 48_000), (44_100, 64_000), (48_000, 64_000)] {
        let (config, header, _) = by_default(fs, 2, bits_per_second, true);
        let len = 2 * fs as usize;
        let line = |hz: f64| (hz * 65536.0 / f64::from(fs)).round() as usize;
        for hz in (900..4000).step_by(300).map(f64::from) {
            let tone = |t: usize| 0.05 * (TAU * hz * t as f64 / f64::from(fs)).sin();
            let input: Vec<f64> = (0..len)
                .map(|t| tone(t) + if t % 4001 == 0 { 0.7 } else { 0.0 })
                .collect();
            let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
            let mut stream = Vec::new();
            encoder.encode(&[&input[..], &input], &mut stream);
            encoder.finish(&mut stream);
            let from = 8192;
            let peak = |s: &[f64]| s[line(hz - 3.0)..line(hz + 3.0)].iter().sum::<f64>();
            let original = peak(&spectrum(&input, from));
            for (name, decode) in [
                ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
                ("faad", faad_decode),
            ] {
                let (decoded, _, channels) = decode(&stream);
                assert_eq!(decoded.diagnostics, "", "{name}");
                let s = spectrum(&channel(&decoded.samples, channels, 0), DELAY + from);
                let level = 10.0 * (peak(&s) / original).log10();
                assert!(
                    level.abs() < 3.0,
                    "{name}, {fs} Hz, {bits_per_second} bit/s, {hz} Hz: {level:.1} dB"
                );
            }
        }
    }
}

/// The largest exponents `x` of the energies `64 * 2^x` that the
/// envelopes of `stream`, of `channels` at `fs` coded with `header` and
/// `bands`, dequantize to (4.6.18.3.5): of channels coded alone, `E / a`,
/// and of coupled pairs, `E_0 / a + 1`.
fn exponents(
    stream: &[u8],
    fs: u32,
    channels: usize,
    header: Header,
    bands: &BandTables,
) -> [f64; 2] {
    let mut most = [f64::NEG_INFINITY; 2];
    let mut held: Vec<Option<(Vec<i32>, bool)>> = vec![None; channels];
    for frame in frames(stream) {
        let block = raw_data_block(adts_frame(frame).raw_data_block, core(fs));
        let fill = &block.fills[0];
        let (read, _, _) = extension_payload(
            &fill.payload,
            fill.payload.len(),
            channels == 2,
            fs,
            Some(&header),
        );
        if read.header.is_some() {
            held = vec![None; channels];
        }
        let (grids, data, coupled) = match &read.data {
            ElementData::Single(g, c) => (vec![g], vec![c], false),
            ElementData::Coupled(g, [c0, c1]) => (vec![g, g], vec![c0, c1], true),
            ElementData::Independent([g0, g1], [c0, c1]) => (vec![g0, g1], vec![c0, c1], false),
        };
        for (ch, (grid, c)) in grids.iter().zip(data).enumerate() {
            let delta = if coupled && ch == 1 { 2 } else { 1 };
            let previous = (held[ch].clone())
                .map(|(v, high)| time_reference(&v, high, grid.freq_res(0), bands));
            let envelopes = values(&c.envelopes, &c.df_env, delta, previous, |p, l| {
                time_reference(p, grid.freq_res(l - 1), grid.freq_res(l), bands)
            });
            let last = envelopes.len() - 1;
            held[ch] = Some((envelopes[last].clone(), grid.freq_res(last)));
            if coupled && ch == 1 {
                continue;
            }
            let a = if header.amp_res && !grid.forces_fine_steps() {
                1.0
            } else {
                2.0
            };
            for &e in envelopes.iter().flatten() {
                let x = f64::from(e) / a + if coupled { 1.0 } else { 0.0 };
                let kind = usize::from(coupled);
                most[kind] = most[kind].max(x);
            }
        }
    }
    most
}

/// Noise at 65536 times full scale, the loudest input the encoder takes,
/// in bursts, mono and stereo, alike in both channels or in one only, at
/// steps of 1.5 and 3.0 dB, decodes in ffmpeg and FAAD2 without
/// diagnostics: its envelopes are sent at an exponent of 60 at the most,
/// which they reach, alone and coupled.
#[test]
fn ffmpeg_and_faad_decode_envelopes_of_the_loudest_input() {
    let fs = 44_100;
    let (header, bands) = header(fs, 0.12 * f64::from(fs));
    let len = fs as usize;
    let white = noise(len, 3);
    let period = fs as usize / 5;
    let loud: Vec<f64> = (white.iter().enumerate())
        .map(|(t, x)| 65536.0 * x * if t % period < period / 4 { 1.0 } else { 0.5 })
        .collect();
    let silent = vec![0.0; len];
    let mut reached = [false; 2];
    for amp_res in [false, true] {
        let header = Header { amp_res, ..header };
        for input in [
            vec![loud.clone()],
            vec![loud.clone(), loud.clone()],
            vec![loud.clone(), silent.clone()],
        ] {
            let bits_per_second = 32_000 * input.len() as u32;
            let stream = encode(&input, fs, bits_per_second, header);
            let most = exponents(&stream, fs, input.len(), header, &bands);
            for (kind, x) in most.into_iter().enumerate() {
                assert!(
                    x <= 60.0,
                    "amp_res {amp_res}, {} channels: {most:?}",
                    input.len()
                );
                reached[kind] |= x == 60.0;
            }
            for (name, decode) in [
                ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
                ("faad", faad_decode),
            ] {
                let (decoded, _, _) = decode(&stream);
                assert_eq!(
                    decoded.diagnostics,
                    "",
                    "{name}, amp_res {amp_res}, {} channels",
                    input.len()
                );
            }
        }
    }
    assert_eq!(reached, [true; 2]);
}

/// A loud burst of a tone in the core's band, after faint noise or a tail
/// that decays into it, coded with perceptual noise substitution in the
/// core, decodes in ffmpeg and FAAD2 at its level: the faint noise does
/// not hold the core's `global_gain` down below the burst's lines.
#[test]
fn ffmpeg_and_faad_decode_a_burst_after_faint_noise() {
    let fs = 44_100;
    let len = 12 * 2 * FRAME_SAMPLES;
    let (at, width) = (9900, 400);
    let faint = noise(len, 11);
    let burst = |t: usize| {
        if (at..at + width).contains(&t) {
            let shape = (PI * (t - at) as f64 / width as f64).sin();
            0.8 * shape * (TAU * 1000.0 * t as f64 / f64::from(fs)).sin()
        } else {
            0.0
        }
    };
    let floor =
        |level: f64| -> Vec<f64> { (0..len).map(|t| burst(t) + level * faint[t]).collect() };
    let decay: Vec<f64> = (0..len)
        .map(|t| {
            burst(t)
                + if t < at {
                    0.8 * (-0.006 * t as f64).exp() * faint[t]
                } else {
                    0.0
                }
        })
        .collect();
    for (channels, bits_per_second, input) in [
        (1, 32_000, floor(1e-25)),
        (1, 32_000, decay),
        (2, 48_000, floor(1e-26)),
    ] {
        let (config, header, _) = by_default(fs, channels, bits_per_second, true);
        let mut encoder = SbrStreamEncoder::new(config, header).unwrap();
        let mut stream = Vec::new();
        encoder.encode(&vec![&input[..]; channels], &mut stream);
        encoder.finish(&mut stream);
        for (name, decode) in [
            ("ffmpeg", ffmpeg_decode as fn(&[u8]) -> _),
            ("faad", faad_decode),
        ] {
            let (decoded, _, decoded_channels) = decode(&stream);
            assert_eq!(decoded.diagnostics, "", "{name}");
            for c in 0..channels {
                let decoded = channel(&decoded.samples, decoded_channels, c);
                let span = &decoded[DELAY + at..DELAY + at + width];
                let peak = span.iter().fold(0.0, |p: f64, x| p.max(x.abs()));
                let level = 20.0 * (peak / 0.8).log10();
                assert!(
                    level.abs() < 1.0,
                    "{name}, {channels} channels at {bits_per_second}, channel {c}: the burst {level:.2} dB off"
                );
            }
        }
    }
}

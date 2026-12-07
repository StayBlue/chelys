// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! HE-AAC and HE-AAC v2 streams in ADTS with independent frames
//! (`Config::independent_frames_every`), cut into segments at them, as
//! ffmpeg and FAAD2 decode each segment on its own; and the fragments of
//! `chelys-mp4` of the same duration, which start at them. And HE-AAC v2
//! started at frames without the headers, in ADTS and MP4, which FAAD2
//! takes for mono and ffmpeg does not. And streams whose every frame
//! carries the headers, started at the frames before a frame, in ADTS and
//! MP4, to find the pre-roll.
//!
//! A segment's output is compared with the whole stream's block by block:
//! the noise that SBR adds is drawn afresh wherever a decoder starts, and
//! never decodes sample for sample alike, so the high band is compared by
//! its energy, the stereo image by the share of the side signal, and the
//! low band, where the core is coded without perceptual noise
//! substitution, whose noise is drawn afresh too, by its difference.

use std::f64::consts::TAU;
use std::num::NonZeroU32;

use chelys::mp4::FragmentOptions;
use chelys::mp4::Writer;
use chelys::mp4::aac::Config as Mp4Config;
use chelys::mp4::aac::encode::FragmentedEncoder;
use chelys_aac::internals::raw_data_block::decoder::{adts_frame, raw_data_block_of};
use chelys_aac::internals::sampling_frequency::SamplingFrequency;
use chelys_aac::internals::sbr::decoder::extension_payload_with_ps;
use chelys_aac::{Config, Encoder, Framing, Profile, Rate};
use chelys_conformance::{Decoded, faad, ffmpeg};

const FS: u32 = 44_100;

/// The samples of each channel a frame decodes to.
const FRAME: usize = 2048;

/// 2.7 seconds: 58.14 frames, so that the frames chosen, 58, 116, 174 and
/// 233, are none of them every 10th, which carry the headers without the
/// option.
const PERIOD: u32 = 119_070;

/// The frames between those that carry the headers without the option.
const HEADER_INTERVAL: usize = 10;

/// The cases: HE-AAC in mono and stereo, and HE-AAC v2, at a constant and
/// a mean rate.
const CASES: [(Profile, usize, Rate); 6] = [
    (
        Profile::He,
        1,
        Rate::Constant {
            bits_per_second: 24_000,
        },
    ),
    (
        Profile::He,
        1,
        Rate::Mean {
            bits_per_second: 24_000,
        },
    ),
    (
        Profile::He,
        2,
        Rate::Constant {
            bits_per_second: 48_000,
        },
    ),
    (
        Profile::He,
        2,
        Rate::Mean {
            bits_per_second: 48_000,
        },
    ),
    (
        Profile::HeV2,
        2,
        Rate::Constant {
            bits_per_second: 32_000,
        },
    ),
    (
        Profile::HeV2,
        2,
        Rate::Mean {
            bits_per_second: 32_000,
        },
    ),
];

/// A decoder's output of a stream in ADTS.
type Decode = fn(&[u8]) -> Decoded;

const DECODERS: [(&str, Decode); 2] = [("ffmpeg", ffmpeg::decode_aac), ("FAAD2", faad::decode_aac)];

/// Twelve seconds of a tone over noise that turns loud and quiet every
/// 20000 samples, in `channels` channels, interleaved: in two, a second
/// tone, and noise partly shared, so that the image is wide.
fn input(channels: usize) -> Vec<f64> {
    let mut seed = 5u64;
    let mut noise = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    (0..12 * FS as usize)
        .flat_map(|t| {
            let s = t as f64 / f64::from(FS);
            let level = if (t / 20_000) % 2 == 0 { 0.05 } else { 0.2 };
            let (a, b) = (noise(), noise());
            let left = 0.1 * (TAU * 440.0 * s).sin() + level * a;
            let right = 0.1 * (TAU * 660.0 * s).sin() + level * (0.3 * a + 0.6 * b);
            [left, right].into_iter().take(channels)
        })
        .collect()
}

fn frames(config: Config, pcm: &[f64]) -> Vec<Vec<u8>> {
    let mut encoder = Encoder::new(config).unwrap();
    let mut frames = Vec::new();
    let mut out = |frame: &[u8]| frames.push(frame.to_vec());
    encoder.encode_interleaved(pcm, &mut out).unwrap();
    encoder.finish(&mut out);
    frames
}

/// The frames chosen past the first, of `frames`, that leave a segment of
/// a dozen frames at least: those nearest each multiple of [`PERIOD`], the
/// later of two as near.
fn cuts(frames: usize) -> Vec<usize> {
    let cuts: Vec<usize> = (1..)
        .map(|n: usize| (2 * n * PERIOD as usize + FRAME) / (2 * FRAME))
        .take_while(|&j| j + 12 <= frames)
        .collect();
    assert_eq!(cuts, [58, 116, 174, 233]);
    cuts
}

/// The output of a decoder, each channel apart.
struct Output {
    channels: Vec<Vec<f64>>,
    diagnostics: String,
}

/// Whether `output` holds the channels of a stream of `channels`: a mono
/// stream in ADTS may be decoded to two, as it could carry parametric
/// stereo.
fn decodes_all(channels: usize, output: &Output) -> bool {
    matches!((channels, output.channels.len()), (1, 1 | 2) | (2, 2))
}

/// `decode`'s output of `frames`, which is to be every frame's samples in
/// as many channels as the whole stream's.
fn decode(decode: Decode, frames: &[Vec<u8>]) -> Output {
    output(decode(&frames.concat()), frames.len() * FRAME)
}

/// The channels of `decoded`, which is to be `per_channel` samples of each.
fn output(decoded: Decoded, per_channel: usize) -> Output {
    let channels = decoded.samples.len() / per_channel;
    let channels = if channels > 0 && decoded.samples.len() == channels * per_channel {
        channels
    } else {
        // Cut short by an error: its diagnostics say so.
        assert!(!decoded.diagnostics.is_empty());
        1
    };
    Output {
        channels: (0..channels)
            .map(|c| {
                (decoded.samples.iter().skip(c).step_by(channels))
                    .map(|&v| f64::from(v))
                    .collect()
            })
            .collect(),
        diagnostics: decoded.diagnostics,
    }
}

/// The samples of a block compared.
const BLOCK: usize = 256;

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
        let angle = -TAU / len as f64;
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

/// The spectrum of the block of `x` from `from`, windowed.
fn spectrum(x: &[f64], from: usize) -> (Vec<f64>, Vec<f64>) {
    let mut re: Vec<f64> = (0..BLOCK)
        .map(|i| (0.5 - 0.5 * (TAU * (i as f64 + 0.5) / BLOCK as f64).cos()) * x[from + i])
        .collect();
    let mut im = vec![0.0; BLOCK];
    fft(&mut re, &mut im);
    (re, im)
}

/// The lines of a block's spectrum from `lo` to `hi` Hz.
fn lines(lo: f64, hi: f64) -> std::ops::Range<usize> {
    let line = |hz: f64| (hz / f64::from(FS) * BLOCK as f64).round() as usize;
    line(lo)..line(hi)
}

/// How a block of a segment's output is unlike the whole stream's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Unlike {
    /// The low band, from 100 Hz to 4 kHz, all within the AAC core, below
    /// where SBR starts in every case: its difference from the whole
    /// stream's is less than 20 dB under it.
    low: bool,
    /// The high band, from 8 to 16 kHz, all within SBR's: its energy is
    /// more than 6 dB from the whole stream's. SBR's noise, and the noise
    /// of perceptual noise substitution it patches from the core, take a
    /// block's energy 3 dB from it now and then.
    high: bool,
    /// The share of the side signal in a pair's energy is more than 15%
    /// from the whole stream's, or than 0.0075 where that is under 0.05.
    side: bool,
    /// The share is under half the whole stream's, where that is 0.05 or
    /// more: the image narrowed toward mono.
    narrow: bool,
}

/// How the block of `part` from `at` is unlike that of `whole` from
/// `whole_at`.
fn unlike(part: &Output, at: usize, whole: &Output, whole_at: usize) -> Unlike {
    let (mut difference, mut low, mut high, mut whole_high) = (0.0, 0.0, 0.0, 0.0);
    for (p, w) in part.channels.iter().zip(&whole.channels) {
        let (pr, pi) = spectrum(p, at);
        let (wr, wi) = spectrum(w, whole_at);
        for k in lines(100.0, 4000.0) {
            difference += (pr[k] - wr[k]).powi(2) + (pi[k] - wi[k]).powi(2);
            low += wr[k].powi(2) + wi[k].powi(2);
        }
        for k in lines(8000.0, 16_000.0) {
            high += pr[k].powi(2) + pi[k].powi(2);
            whole_high += wr[k].powi(2) + wi[k].powi(2);
        }
    }
    let side = |x: &Output, at: usize| {
        let [l, r] = [&x.channels[0], &x.channels[1]];
        let (mut side, mut total) = (0.0, 0.0);
        for i in at..at + BLOCK {
            side += (l[i] - r[i]).powi(2);
            total += l[i].powi(2) + r[i].powi(2);
        }
        side / total
    };
    let pair = part.channels.len() == 2;
    let (part_side, whole_side) = match pair {
        true => (side(part, at), side(whole, whole_at)),
        false => (0.0, 0.0),
    };
    Unlike {
        low: difference > low / 100.0,
        high: (high / whole_high).log10().abs() > 0.6,
        side: pair && (part_side - whole_side).abs() > 0.15 * whole_side.max(0.05),
        narrow: pair && whole_side >= 0.05 && part_side < whole_side / 2.0,
    }
}

/// The blocks compared after a segment's start: 10 frames.
const BLOCKS: usize = 10 * FRAME / BLOCK;

/// The samples of the output of `part`, the segment from frame `from` of
/// a stream whose whole output is `whole`, from the start of frame `j`'s,
/// before which some block of the next [`BLOCKS`] is unlike the whole
/// stream's in what `counts` takes.
fn settled(
    part: &Output,
    whole: &Output,
    from: usize,
    j: usize,
    counts: fn(Unlike) -> bool,
) -> usize {
    let into = (j - from) * FRAME;
    (0..BLOCKS)
        .filter(|&b| {
            let at = into + b * BLOCK;
            counts(unlike(part, at, whole, from * FRAME + at))
        })
        .map(|b| (b + 1) * BLOCK)
        .max()
        .unwrap_or(0)
}

fn sbr(u: Unlike) -> bool {
    u.high
}

fn sbr_and_ps(u: Unlike) -> bool {
    u.high || u.narrow
}

fn any(u: Unlike) -> bool {
    u.low || u.high || u.side
}

/// The most samples at the start of a segment from a frame chosen whose
/// output is unlike the whole stream's, as its decoder's filter banks start
/// empty: a frame and a quarter under HE-AAC, and a frame and seven
/// eighths under HE-AAC v2, whose parametric stereo's take longer to fill.
fn start_unlike(profile: Profile) -> usize {
    match profile {
        Profile::He => 2560,
        _ => 3840,
    }
}

/// A segment that starts with a frame chosen decodes SBR, and parametric
/// stereo, from its start: each decoder gives every frame of it, logs
/// nothing, and from [`start_unlike`] on gives the high band at the whole
/// stream's level, and under HE-AAC v2 two channels of its image, not
/// mono. Cut at the same frames, a stream without the option decodes
/// AAC-LC alone until the next frame that carries the headers, the high
/// band missing; FAAD2, which takes a segment of HE-AAC v2 that starts so
/// for mono, stops with an error at that frame (see
/// [`hev2_from_frames_without_the_headers`]).
#[test]
fn segments_decode_sbr_and_ps_from_their_start() {
    for (profile, channels, rate) in CASES {
        let pcm = input(channels);
        let config = Config::new(FS, channels, rate).profile(profile);
        let independent = frames(
            config.independent_frames_every(NonZeroU32::new(PERIOD)),
            &pcm,
        );
        let plain = frames(config, &pcm);
        for (name, decoder) in DECODERS {
            let case = format!("{name}, {profile:?}, {channels} channels, {rate:?}");
            let whole = decode(decoder, &independent);
            let plain_whole = decode(decoder, &plain);
            assert_eq!(whole.diagnostics, "", "{case}");
            assert_eq!(plain_whole.diagnostics, "", "{case}");
            assert!(decodes_all(channels, &whole), "{case}");
            assert_eq!(plain_whole.channels.len(), whole.channels.len(), "{case}");
            for j in cuts(independent.len()) {
                let part = decode(decoder, &independent[j..]);
                assert_eq!(part.diagnostics, "", "{case}: from frame {j}");
                assert_eq!(part.channels.len(), whole.channels.len(), "{case}: {j}");
                // The image of noise coded by perceptual noise
                // substitution is drawn afresh too: only whether
                // parametric stereo's is narrowed is compared.
                let counts = match profile {
                    Profile::HeV2 => sbr_and_ps,
                    _ => sbr,
                };
                let after = settled(&part, &whole, j, j, counts);
                assert!(
                    after <= start_unlike(profile),
                    "{case}: from frame {j}, unlike for {after} samples"
                );
                // Without the option, until the next header.
                let next = j.next_multiple_of(HEADER_INTERVAL);
                let part = decode(decoder, &plain[j..]);
                if name == "FAAD2" && profile == Profile::HeV2 {
                    assert!(
                        part.diagnostics.contains("Invalid number of channels"),
                        "{case}: from frame {j}: {:?}",
                        part.diagnostics
                    );
                    continue;
                }
                assert_eq!(part.diagnostics, "", "{case}: from frame {j}");
                assert_eq!(
                    part.channels.len(),
                    plain_whole.channels.len(),
                    "{case}: from frame {j}"
                );
                let blocks = (start_unlike(profile)..(next - j) * FRAME)
                    .step_by(BLOCK)
                    .take_while(|at| at + BLOCK <= (next - j) * FRAME);
                for at in blocks {
                    let what = format!("{case}: from frame {j} without the option, at {at}");
                    assert!(
                        unlike(&part, at, &plain_whole, j * FRAME + at).high,
                        "{what}"
                    );
                    if profile == Profile::HeV2 {
                        let [l, r] = [&part.channels[0], &part.channels[1]];
                        assert!(l[at..at + BLOCK] == r[at..at + BLOCK], "{what}: not mono");
                    }
                }
            }
        }
    }
}

/// With the core coded without perceptual noise substitution, so that its
/// band is compared too, a segment that starts with a frame chosen is
/// unlike the whole stream for [`start_unlike`] samples at most. Starting
/// at the frame before, whose window the frame's overlaps but which
/// carries no headers, the frame's output is unlike the whole stream's for
/// its first 512 samples at most under HE-AAC, in both decoders, and 2048
/// under HE-AAC v2 in ffmpeg; FAAD2 takes that segment of HE-AAC v2 for
/// mono, and stops with an error at the frame chosen (see
/// [`hev2_from_frames_without_the_headers`]).
#[test]
fn segments_differ_from_the_whole_stream_at_their_start_only() {
    for (profile, channels, rate) in CASES {
        let pcm = input(channels);
        let config = Config::new(FS, channels, rate)
            .profile(profile)
            .noise_substitution(false)
            .independent_frames_every(NonZeroU32::new(PERIOD));
        let independent = frames(config, &pcm);
        for (name, decoder) in DECODERS {
            let case = format!("{name}, {profile:?}, {channels} channels, {rate:?}");
            let whole = decode(decoder, &independent);
            assert_eq!(whole.diagnostics, "", "{case}");
            assert!(decodes_all(channels, &whole), "{case}");
            for j in cuts(independent.len()) {
                let part = decode(decoder, &independent[j..]);
                assert_eq!(part.diagnostics, "", "{case}: from frame {j}");
                assert_eq!(
                    part.channels.len(),
                    whole.channels.len(),
                    "{case}: from frame {j}"
                );
                let after = settled(&part, &whole, j, j, any);
                assert!(
                    after <= start_unlike(profile),
                    "{case}: from frame {j}, unlike for {after} samples"
                );
                let part = decode(decoder, &independent[j - 1..]);
                let rolled = match (name, profile) {
                    ("FAAD2", Profile::HeV2) => {
                        assert!(
                            part.diagnostics.contains("Invalid number of channels"),
                            "{case}: from frame {}: {:?}",
                            j - 1,
                            part.diagnostics
                        );
                        continue;
                    }
                    (_, Profile::He) => 512,
                    _ => 2048,
                };
                assert_eq!(part.diagnostics, "", "{case}: from frame {}", j - 1);
                assert_eq!(
                    part.channels.len(),
                    whole.channels.len(),
                    "{case}: from frame {}",
                    j - 1
                );
                let after = settled(&part, &whole, j - 1, j, any);
                assert!(
                    after <= rolled,
                    "{case}: from frame {}, frame {j} unlike for {after} samples",
                    j - 1
                );
            }
        }
    }
}

/// Whether each of `frames`, in ADTS, carries the SBR header, and under
/// HE-AAC v2 the PS header too.
fn headers(frames: &[Vec<u8>], pair: bool) -> Vec<bool> {
    let core = SamplingFrequency::from_hz(FS / 2).unwrap();
    let (mut sbr, mut ps) = (None, None);
    (frames.iter())
        .map(|frame| {
            let block = raw_data_block_of(adts_frame(frame).raw_data_block, core, true);
            let fill = &block.fills[0];
            let (read, current, _) = extension_payload_with_ps(
                &fill.payload,
                fill.payload.len(),
                pair,
                FS,
                sbr.as_ref(),
                ps,
            );
            sbr = Some(current);
            if let Some(data) = &read.ps {
                ps = Some(data.config);
                assert_eq!(data.header, read.header.is_some());
            }
            read.header.is_some()
        })
        .collect()
}

/// A fragmented file whose fragments last as long as the period has each
/// start with a frame chosen, which carries the headers.
#[test]
fn fragments_of_the_period_start_with_the_headers() {
    for (profile, channels, rate) in [CASES[2], CASES[4]] {
        let pcm = input(channels);
        let config = Config::new(FS, channels, rate)
            .profile(profile)
            .independent_frames_every(NonZeroU32::new(PERIOD));
        let options = FragmentOptions::default().fragment_samples(NonZeroU32::new(PERIOD).unwrap());
        let mut encoder = FragmentedEncoder::new(config, options).unwrap();
        let mut starts = Vec::new();
        let mut out = |_: &[u8], info: chelys::mp4::FragmentInfo| {
            starts.push(info.decode_time as usize / FRAME);
        };
        encoder.encode_interleaved(&pcm, &mut out).unwrap();
        encoder.finish(&mut out).unwrap();
        let frames = frames(config, &pcm);
        let mut expected = vec![0];
        expected.extend(cuts(frames.len()));
        assert_eq!(starts, expected, "{profile:?}");
        let headers = headers(&frames, channels == 2 && profile == Profile::He);
        assert!(starts.iter().all(|&j| headers[j]), "{profile:?}");
    }
}

/// The frames of HE-AAC v2 in ADTS and raw, the latter in an MP4 file
/// written by `chelys-mp4` from frame `from` on, at 32 kbit/s, of three
/// seconds of the input, with the headers in every frame where `every`.
struct V2Cut {
    adts: Vec<u8>,
    mp4: Vec<u8>,
    /// The frames from `from` on.
    frames: usize,
}

fn v2_cuts(every: bool, starts: &[usize]) -> Vec<V2Cut> {
    let pcm = &input(2)[..2 * 3 * FS as usize];
    let config = Config::new(
        FS,
        2,
        Rate::Constant {
            bits_per_second: 32_000,
        },
    )
    .profile(Profile::HeV2)
    .independent_frames_every(every.then(|| NonZeroU32::new(2048).unwrap()));
    let raw_config = config.framing(Framing::Raw);
    let (adts, raw) = (frames(config, pcm), frames(raw_config, pcm));
    let asc = Encoder::new(raw_config).unwrap().audio_specific_config();
    (starts.iter())
        .map(|&from| {
            let track = Mp4Config::from_audio_specific_config(&asc, None).unwrap();
            let mut writer = Writer::new(track);
            for frame in &raw[from..] {
                writer.push(frame).unwrap();
            }
            let mut mp4 = Vec::new();
            writer.finish(None, &mut mp4).unwrap();
            V2Cut {
                adts: adts[from..].concat(),
                mp4,
                frames: adts.len() - from,
            }
        })
        .collect()
}

/// The correlation of `a` and `b`.
fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let ab: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let aa: f64 = a.iter().map(|x| x * x).sum();
    let bb: f64 = b.iter().map(|x| x * x).sum();
    ab / (aa * bb).sqrt()
}

/// Every other of `samples` from `first`.
fn every_other(samples: &[f32], first: usize) -> Vec<f64> {
    (samples.iter().skip(first).step_by(2))
        .map(|&s| f64::from(s))
        .collect()
}

/// Under HE-AAC v2, a decoder that starts at a frame without the headers,
/// the default's frames but every 10th, is to give two channels from the
/// start, the mono signal in both until the first PS header (ISO/IEC
/// 14496-3, 1.6.6.3, Table 1.33 and 8.6.6.2). ffmpeg does, in ADTS and in
/// MP4. FAAD2 takes the stream for mono: in ADTS, it gives one channel up
/// to the next frame with the headers, and refuses every frame from it
/// with "Invalid number of channels"; in MP4, it logs nothing, but gives
/// one channel: the frames up to the next with the headers, then the
/// frames from it in two channels interleaved, as one channel of twice
/// their samples. With the headers in every frame, both give two channels
/// from every start, in both, and log nothing. Of an MP4 file, which has
/// no edit list here, FAAD2 gives a frame's samples fewer than the frames
/// decode to.
#[test]
fn hev2_from_frames_without_the_headers() {
    let starts = [1, 5, 13];
    for (&from, cut) in starts.iter().zip(v2_cuts(false, &starts)) {
        let n = cut.frames;
        // The frames before the next with the headers.
        let mono = from.next_multiple_of(HEADER_INTERVAL) - from;
        let what = format!("from frame {from}");
        for (container, decoded) in [
            ("ADTS", ffmpeg::decode_aac(&cut.adts)),
            ("MP4", ffmpeg::decode_mp4(&cut.mp4)),
        ] {
            let what = format!("ffmpeg, {container}, {what}");
            assert_eq!(decoded.diagnostics, "", "{what}");
            assert_eq!(decoded.samples.len(), 2 * FRAME * n, "{what}");
            let (left, right) = (
                every_other(&decoded.samples, 0),
                every_other(&decoded.samples, 1),
            );
            assert!(
                left[..mono * FRAME] == right[..mono * FRAME],
                "{what}: mono first"
            );
            let next = mono * FRAME..(mono + 1) * FRAME;
            let side: f64 = next.clone().map(|i| (left[i] - right[i]).powi(2)).sum();
            let total: f64 = next.map(|i| left[i].powi(2) + right[i].powi(2)).sum();
            assert!(side > 0.05 * total, "{what}: stereo after");
        }
        let decoded = faad::decode_aac(&cut.adts);
        let what = format!("FAAD2, ADTS, {what}");
        assert_eq!(faad::channels(&cut.adts), 1, "{what}");
        assert_eq!(decoded.samples.len(), mono * FRAME, "{what}");
        let refusals = decoded.diagnostics.lines().collect::<Vec<_>>();
        assert_eq!(refusals.len(), n - mono, "{what}");
        assert!(
            refusals
                .iter()
                .all(|&line| line == "Error: Invalid number of channels"),
            "{what}: {refusals:?}"
        );
        // In MP4: the mono frames, a frame's samples fewer, then the rest
        // interleaved, which follow ffmpeg's two channels where taken as
        // pairs, and not as one channel.
        let decoded = faad::decode_mp4(&cut.mp4);
        let what = format!("FAAD2, MP4, from frame {from}");
        assert_eq!(decoded.diagnostics, "", "{what}");
        assert_eq!(faad::channels_mp4(&cut.mp4), 1, "{what}");
        let at = (mono - 1) * FRAME;
        assert_eq!(decoded.samples.len(), at + 2 * FRAME * (n - mono), "{what}");
        let stereo = &decoded.samples[at..];
        let ffmpeg = ffmpeg::decode_aac(&cut.adts).samples;
        let ffmpeg = &ffmpeg[2 * mono * FRAME..];
        // Two frames in, past where the starts differ.
        let span = 2 * FRAME..stereo.len() / 2;
        let [left, right] = [0, 1].map(|c| every_other(stereo, c)[span.clone()].to_vec());
        let [ff_left, ff_right] = [0, 1].map(|c| every_other(ffmpeg, c)[span.clone()].to_vec());
        let one: Vec<f64> = stereo[span.clone()].iter().map(|&s| f64::from(s)).collect();
        let (l, r, one) = (
            correlation(&left, &ff_left),
            correlation(&right, &ff_right),
            correlation(&one, &ff_left),
        );
        assert!(
            l > 0.5 && r > 0.5 && one.abs() < 0.1,
            "{what}: {l}, {r}, {one}"
        );
    }
    for (&from, cut) in starts.iter().zip(v2_cuts(true, &starts)) {
        let n = cut.frames;
        for (name, decoded, channels, frames) in [
            ("ffmpeg, ADTS", ffmpeg::decode_aac(&cut.adts), 2, n),
            ("ffmpeg, MP4", ffmpeg::decode_mp4(&cut.mp4), 2, n),
            (
                "FAAD2, ADTS",
                faad::decode_aac(&cut.adts),
                faad::channels(&cut.adts),
                n,
            ),
            (
                "FAAD2, MP4",
                faad::decode_mp4(&cut.mp4),
                faad::channels_mp4(&cut.mp4),
                n - 1,
            ),
        ] {
            let what = format!("{name}, headers in every frame, from frame {from}");
            assert_eq!(decoded.diagnostics, "", "{what}");
            assert_eq!(channels, 2, "{what}");
            assert_eq!(decoded.samples.len(), 2 * FRAME * frames, "{what}");
            let (left, right) = (
                every_other(&decoded.samples, 0),
                every_other(&decoded.samples, 1),
            );
            let first = FRAME..2 * FRAME;
            let side: f64 = first.clone().map(|i| (left[i] - right[i]).powi(2)).sum();
            let total: f64 = first.map(|i| left[i].powi(2) + right[i].powi(2)).sum();
            assert!(side > 0.05 * total, "{what}: stereo from the start");
        }
    }
}

/// Where every frame carries the headers, the frames a decoder decodes
/// before a frame for its output to be the whole stream's, as
/// `Encoder::pre_roll` gives them: 2.
const EVERY_FRAME_PRE_ROLL: usize = 2;

/// With the headers in every frame, and the core coded without perceptual
/// noise substitution, a decoder that starts [`EVERY_FRAME_PRE_ROLL`]
/// frames before a frame gives the frame's output like the whole stream's
/// over the 10 frames from it, and one that starts a frame later does not:
/// its first 512 to 768 samples are unlike under HE-AAC, and 512 to 1536
/// under HE-AAC v2. In ffmpeg and FAAD2, in ADTS and in an MP4 file of
/// `chelys-mp4`'s; FAAD2 leaves out the output of an MP4 file's first
/// frame, which has no edit list.
#[test]
fn two_frames_before_suffice_where_every_frame_carries_the_headers() {
    let mp4 = |frames: &[Vec<u8>], asc: &[u8]| {
        let config = Mp4Config::from_audio_specific_config(asc, None).unwrap();
        let mut writer = Writer::new(config.pre_roll(EVERY_FRAME_PRE_ROLL as u16));
        for frame in frames {
            writer.push(frame).unwrap();
        }
        let mut file = Vec::new();
        writer.finish(None, &mut file).unwrap();
        file
    };
    // Each decoder, whether it reads an MP4 file, and the frames whose
    // output it leaves out.
    let decoders: [(&str, Decode, bool, usize); 4] = [
        ("ffmpeg, ADTS", ffmpeg::decode_aac, false, 0),
        ("FAAD2, ADTS", faad::decode_aac, false, 0),
        ("ffmpeg, MP4", ffmpeg::decode_mp4, true, 0),
        ("FAAD2, MP4", faad::decode_mp4, true, 1),
    ];
    let inputs = [input(1), input(2)];
    for (profile, channels, rate) in CASES {
        let pcm = &inputs[channels - 1][..channels * 4 * FS as usize];
        let config = Config::new(FS, channels, rate)
            .profile(profile)
            .noise_substitution(false)
            .independent_frames_every(NonZeroU32::new(FRAME as u32));
        let encoder = Encoder::new(config).unwrap();
        assert_eq!(encoder.pre_roll(), EVERY_FRAME_PRE_ROLL);
        let raw = config.framing(Framing::Raw);
        let asc = Encoder::new(raw).unwrap().audio_specific_config();
        let (adts, raw) = (frames(config, pcm), frames(raw, pcm));
        for (name, decoder, in_mp4, dropped) in decoders {
            let case = format!("{name}, {profile:?}, {channels} channels, {rate:?}");
            let decode = |from: usize| {
                let decoded = match in_mp4 {
                    true => decoder(&mp4(&raw[from..], &asc)),
                    false => decoder(&adts[from..].concat()),
                };
                output(decoded, (adts.len() - from - dropped) * FRAME)
            };
            let whole = decode(0);
            assert_eq!(whole.diagnostics, "", "{case}");
            assert!(decodes_all(channels, &whole), "{case}");
            for j in [20, 41, 67] {
                for k in [EVERY_FRAME_PRE_ROLL - 1, EVERY_FRAME_PRE_ROLL] {
                    let from = j - k;
                    let part = decode(from);
                    assert_eq!(part.diagnostics, "", "{case}: from frame {from}");
                    assert_eq!(part.channels.len(), whole.channels.len(), "{case}");
                    // Frame j's output, in each, past what was left out.
                    let into = (k - dropped) * FRAME;
                    let unlike_for = (0..BLOCKS)
                        .filter(|&b| {
                            let at = into + b * BLOCK;
                            any(unlike(&part, at, &whole, from * FRAME + at))
                        })
                        .map(|b| (b + 1) * BLOCK)
                        .max()
                        .unwrap_or(0);
                    let what = format!("{case}: frame {j} from frame {from}");
                    let most = match profile {
                        Profile::He => 768,
                        _ => 1536,
                    };
                    match k {
                        EVERY_FRAME_PRE_ROLL => assert_eq!(unlike_for, 0, "{what}"),
                        _ => assert!((512..=most).contains(&unlike_for), "{what}: {unlike_for}"),
                    }
                }
            }
        }
    }
}

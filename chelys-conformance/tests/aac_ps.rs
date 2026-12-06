// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! HE-AAC v2: AAC-LC with SBR and parametric stereo (ISO/IEC 14496-3,
//! Annex 8.A), in ADTS, signalled implicitly, decoded by ffmpeg and FAAD2
//! as black boxes: without complaint, as two channels at twice the core's
//! sampling frequency, the input a fixed delay late, and the level
//! difference and coherence of the channels those of the original in each
//! stereo band.

use std::f64::consts::{PI, TAU};

use chelys_aac::Framing;
use chelys_aac::internals::channel_configuration::ChannelConfiguration;
use chelys_aac::internals::ps::bitstream::Config;
use chelys_aac::internals::rate::Control;
use chelys_aac::internals::raw_data_block::decoder::{adts_frame, raw_data_block_of};
use chelys_aac::internals::sampling_frequency::SamplingFrequency;
use chelys_aac::internals::sbr::bitstream::ElementData;
use chelys_aac::internals::sbr::decoder::extension_payload_with_ps;
use chelys_aac::internals::sbr::stream::{DELAY, SbrStreamEncoder, default_header};
use chelys_aac::internals::{FRAME_SAMPLES, StreamConfig};
use chelys_conformance::{Decoded, faad, ffmpeg};

/// The regions of the test signals, in QMF subbands of `fs / 128` Hz,
/// and the level difference of each, in dB, left over right: values of
/// both the default and the fine grid of IID (Tables 8.25 and 8.26), in
/// the AAC core and in the SBR range. Each lies within a stereo band of 10 (Table 8.45, subbands 3 to
/// 4, 7 to 8, 14 to 22 and 23 to 63) that holds no other region, nor a
/// subband next to one, so that the leakage between subbands does not mix
/// two regions' level differences in a band.
const REGIONS: [((usize, usize), f64); 4] = [
    ((3, 4), 10.0),
    ((7, 8), -10.0),
    ((16, 20), 4.0),
    ((35, 50), -25.0),
];

/// An in-place radix-2 FFT of `re` and `im`, inverse where `inverse`,
/// unscaled.
fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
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
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let angle = sign * 2.0 * PI / len as f64;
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

/// `len` (a power of 2) samples of noise in QMF subbands `k0` to `k1`, of
/// unit power: white noise of random phases, its
/// lines outside the subbands zeroed.
fn band_noise(len: usize, (k0, k1): (usize, usize), seed: u32) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9) ^ 0x1234_5678;
    let mut random = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(state) / f64::from(u32::MAX)
    };
    let (mut re, mut im) = (vec![0.0; len], vec![0.0; len]);
    let line = |subband: usize| subband * len / 128;
    for k in line(k0).max(1)..line(k1 + 1) {
        let phase = TAU * random();
        re[k] = phase.cos();
        im[k] = phase.sin();
        re[len - k] = re[k];
        im[len - k] = -im[k];
    }
    fft(&mut re, &mut im, true);
    let power = re.iter().map(|x| x * x).sum::<f64>() / len as f64;
    re.iter().map(|x| x / power.sqrt()).collect()
}

/// 131072 samples of a pair, about 3 seconds: in each of [`REGIONS`], noise of
/// its level difference, the same in both channels where `coherent`, of
/// two independent sources where not; `late` samples of silence first.
fn pair(coherent: bool, late: usize) -> [Vec<f64>; 2] {
    let len = 1 << 17;
    let mut out = [vec![0.0; len], vec![0.0; len]];
    for (i, &(subbands, iid)) in REGIONS.iter().enumerate() {
        let g = 10f64.powf(iid / 20.0);
        let (a, b) = (g / (1.0 + g * g).sqrt(), 1.0 / (1.0 + g * g).sqrt());
        let s = band_noise(len, subbands, 2 * i as u32 + 1);
        let t = if coherent {
            s.clone()
        } else {
            band_noise(len, subbands, 2 * i as u32 + 2)
        };
        for n in 0..len {
            out[0][n] += 0.05 * a * s[n];
            out[1][n] += 0.05 * b * t[n];
        }
    }
    out.map(|x| {
        let mut y = vec![0.0; late];
        y.extend(x);
        y
    })
}

/// A stream of HE-AAC v2 in ADTS of `input` at `fs`, at `bits_per_second`
/// in all, with SBR's default header, in `config` with `envelopes` a frame.
fn encode(
    input: &[Vec<f64>; 2],
    fs: u32,
    bits_per_second: u32,
    config: Config,
    envelopes: usize,
) -> Vec<u8> {
    let core = StreamConfig {
        sampling_frequency: SamplingFrequency::from_hz(fs / 2).unwrap(),
        channel_configuration: ChannelConfiguration::Mono,
        bits_per_second,
        control: Control::Constant,
        framing: Framing::Adts,
        flags: Default::default(),
        crc_protected: false,
        noise_substitution: true,
        sbr_core: false,
    };
    let header = default_header(&core).unwrap();
    let mut encoder =
        SbrStreamEncoder::new_parametric_stereo(core, header, config, envelopes).unwrap();
    let mut stream = Vec::new();
    encoder.encode(&[&input[0], &input[1]], &mut stream);
    encoder.finish(&mut stream);
    stream
}

fn frame_count(stream: &[u8]) -> usize {
    let mut rest = stream;
    let mut frames = 0;
    while !rest.is_empty() {
        rest = &rest[adts_frame(rest).aac_frame_length..];
        frames += 1;
    }
    frames
}

/// Channel `c` of interleaved stereo `samples`.
fn channel(samples: &[f32], c: usize) -> Vec<f64> {
    samples.chunks_exact(2).map(|s| f64::from(s[c])).collect()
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

/// The level difference in dB, left over right, and the coherence, the
/// magnitude of the normalized cross-spectrum, of each region of
/// [`REGIONS`] of a pair: summed over blocks of 2048 samples,
/// windowed, from the lines half a subband in from each region's edges.
fn stereo_image(left: &[f64], right: &[f64]) -> Vec<(f64, f64)> {
    const N: usize = 2048;
    let window: Vec<f64> = (0..N)
        .map(|n| (PI * (n as f64 + 0.5) / N as f64).sin().powi(2))
        .collect();
    let spectrum = |block: &[f64]| {
        let mut re: Vec<f64> = block.iter().zip(&window).map(|(x, w)| x * w).collect();
        let mut im = vec![0.0; N];
        fft(&mut re, &mut im, false);
        (re, im)
    };
    let mut sums = vec![(0.0, 0.0, 0.0, 0.0); REGIONS.len()];
    for (l, r) in left.chunks_exact(N).zip(right.chunks_exact(N)) {
        let ((lr, li), (rr, ri)) = (spectrum(l), spectrum(r));
        for (sum, &((k0, k1), _)) in sums.iter_mut().zip(&REGIONS) {
            let line = |subband: f64| (subband * N as f64 / 128.0) as usize;
            for k in line(k0 as f64 + 0.5)..line(k1 as f64 + 0.5) {
                sum.0 += lr[k] * lr[k] + li[k] * li[k];
                sum.1 += rr[k] * rr[k] + ri[k] * ri[k];
                sum.2 += lr[k] * rr[k] + li[k] * ri[k];
                sum.3 += li[k] * rr[k] - lr[k] * ri[k];
            }
        }
    }
    sums.iter()
        .map(|&(el, er, re, im)| {
            (
                10.0 * (el / er).log10(),
                (re * re + im * im).sqrt() / (el * er).sqrt(),
            )
        })
        .collect()
}

/// Checks a decoder's output of a stream of `input`: no complaint, two
/// channels at `fs`, two frames of the core's samples for each frame, the
/// input [`DELAY`] late, and in each region, past the first half second,
/// the level difference within 0.5 dB of the original's, 1.5 dB where
/// it is of two independent sources, which the decoder's decorrelator
/// makes, and the
/// coherence above 0.95 where the original's is 1, below 0.6 where it is
/// about 0: as estimated from a few subband samples, the coherence of
/// independent noise is not 0, the less so the shorter the envelopes.
fn check(
    decoded: &Decoded,
    rate: u32,
    input: &[Vec<f64>; 2],
    fs: u32,
    frames: usize,
    coherent: bool,
    what: &str,
) {
    assert_eq!(decoded.diagnostics, "", "{what}");
    assert_eq!(rate, fs, "{what}: the sampling frequency");
    assert_eq!(
        decoded.samples.len(),
        2 * 2 * FRAME_SAMPLES * frames,
        "{what}"
    );
    let (left, right) = (channel(&decoded.samples, 0), channel(&decoded.samples, 1));
    let mono = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
    assert_eq!(
        lag(
            &mono(&input[0], &input[1]),
            &mono(&left, &right),
            DELAY + 200
        ),
        DELAY,
        "{what}: the delay"
    );
    let skip = fs as usize / 2;
    let end = input[0].len();
    let original = stereo_image(&input[0][skip..], &input[1][skip..]);
    let decoded = stereo_image(
        &left[DELAY + skip..DELAY + end],
        &right[DELAY + skip..DELAY + end],
    );
    for ((o, d), ((k0, k1), _)) in original.iter().zip(&decoded).zip(REGIONS) {
        let what = format!("{what}, subbands {k0} to {k1}");
        let iid_error = if coherent { 0.5 } else { 1.5 };
        assert!(
            (d.0 - o.0).abs() < iid_error,
            "{what}: IID {:.2} dB, the original's {:.2}",
            d.0,
            o.0
        );
        if coherent {
            assert!(d.1 > 0.95, "{what}: coherence {:.2}", d.1);
        } else {
            assert!(
                o.1 < 0.1 && d.1 < 0.6,
                "{what}: coherence {:.2}, the original's {:.2}",
                d.1,
                o.1
            );
        }
    }
}

fn ffmpeg_decode(stream: &[u8]) -> (Decoded, u32) {
    let (info, profile) = ffmpeg::probe_aac(stream);
    assert_eq!(profile, "HE-AACv2");
    assert_eq!(info.channels, 2);
    (ffmpeg::decode_aac(stream), info.sample_rate)
}

fn faad_decode(stream: &[u8]) -> (Decoded, u32) {
    (faad::decode_aac(stream), faad::sample_rate(stream))
}

/// Checks both decoders' output of streams of each case.
fn decodes(cases: &[(u32, u32, Config, usize)]) {
    for &(fs, bits, config, envelopes) in cases {
        for coherent in [true, false] {
            for late in [0, 1] {
                let input = pair(coherent, late);
                let stream = encode(&input, fs, bits, config, envelopes);
                let frames = frame_count(&stream);
                let what = |name: &str| {
                    format!(
                        "{name}, {fs} Hz, {bits} bit/s, {config:?}, {envelopes} envelopes, coherent {coherent}, {late} late"
                    )
                };
                let (decoded, rate) = ffmpeg_decode(&stream);
                check(
                    &decoded,
                    rate,
                    &input,
                    fs,
                    frames,
                    coherent,
                    &what("ffmpeg"),
                );
                let (decoded, rate) = faad_decode(&stream);
                check(&decoded, rate, &input, fs, frames, coherent, &what("FAAD2"));
            }
        }
    }
}

const DEFAULT: Config = Config {
    iid_mode: 1,
    icc_mode: 1,
};

#[test]
fn ffmpeg_and_faad_decode_parametric_stereo_at_twice_the_core_rate() {
    decodes(&[
        (32_000, 24_000, DEFAULT, 1),
        (44_100, 24_000, DEFAULT, 1),
        (44_100, 32_000, DEFAULT, 1),
        (48_000, 32_000, DEFAULT, 1),
    ]);
}

#[test]
fn ffmpeg_and_faad_decode_each_configuration_of_the_baseline() {
    let mut cases = Vec::new();
    for iid_mode in [0, 1, 3, 4] {
        for icc_mode in [0, 1] {
            cases.push((44_100, 32_000, Config { iid_mode, icc_mode }, 1));
        }
    }
    for envelopes in [2, 4] {
        cases.push((44_100, 32_000, DEFAULT, envelopes));
    }
    decodes(&cases);
}

/// The frames of `stream` whose SBR payload has an SBR header and is
/// flat: of one envelope of low resolution coded in frequency, all its
/// differences 0; and the most of them that carry a `ps_data()` with a
/// PS header and an envelope coded in frequency.
fn flat_headers(stream: &[u8], fs: u32) -> (usize, usize) {
    let core = SamplingFrequency::from_hz(fs / 2).unwrap();
    let (mut sbr_header, mut ps_config) = (None, None);
    let (mut flat, mut started) = (0, 0);
    let mut rest = stream;
    while !rest.is_empty() {
        let frame = adts_frame(rest);
        rest = &rest[frame.aac_frame_length..];
        let block = raw_data_block_of(frame.raw_data_block, core, true);
        let fill = &block.fills[0];
        let (read, current, _) = extension_payload_with_ps(
            &fill.payload,
            fill.payload.len(),
            false,
            fs,
            sbr_header.as_ref(),
            ps_config,
        );
        sbr_header = Some(current);
        let ps = read.ps.expect("a ps_data()");
        ps_config = Some(ps.config);
        let ElementData::Single(grid, data) = &read.data else {
            panic!("a single channel element");
        };
        let is_flat = grid.envelopes() == 1
            && !grid.freq_res(0)
            && !data.df_env.iter().chain(&data.df_noise).any(|&df| df)
            && (data.envelopes.iter().chain(&data.noise)).all(|v| v[1..].iter().all(|&d| d == 0));
        if read.header.is_some() && is_flat {
            flat += 1;
            if ps.header && !ps.iid.is_empty() && ps.iid.iter().chain(&ps.icc).all(|e| !e.dt) {
                started += 1;
            }
        }
    }
    (flat, started)
}

/// A little above the lowest rate accepted, where the frames with an SBR
/// header are made flat, every one of them carries a PS header that a
/// decoder may start with (8.6.6.2), and both decoders give, without
/// complaint, two channels of the original's level differences.
#[test]
fn ffmpeg_and_faad_decode_parametric_stereo_whose_headers_are_flat() {
    let fs = 44_100;
    for config in [
        Config {
            iid_mode: 1,
            icc_mode: 0,
        },
        DEFAULT,
    ] {
        let core = |bits_per_second| StreamConfig {
            sampling_frequency: SamplingFrequency::from_hz(fs / 2).unwrap(),
            channel_configuration: ChannelConfiguration::Mono,
            bits_per_second,
            control: Control::Constant,
            framing: Framing::Adts,
            flags: Default::default(),
            crc_protected: false,
            noise_substitution: true,
            sbr_core: false,
        };
        let header = default_header(&core(24_000)).unwrap();
        let rates: Vec<u32> = (1..64_000).collect();
        let min = rates[rates.partition_point(|&bits| {
            SbrStreamEncoder::new_parametric_stereo(core(bits), header, config, 1).is_err()
        })];
        let bits = min + 2000;
        let what = format!("{config:?}, {bits} bit/s");
        let input = pair(true, 0);
        let stream = encode(&input, fs, bits, config, 1);
        let (flat, started) = flat_headers(&stream, fs);
        assert!(flat > 0, "{what}: no header frame made flat");
        assert_eq!(
            started, flat,
            "{what}: a flat header frame without a PS header"
        );
        let (frames, skip, end) = (frame_count(&stream), fs as usize / 2, input[0].len());
        let original = stereo_image(&input[0][skip..], &input[1][skip..]);
        for (name, (decoded, rate)) in [
            ("ffmpeg", ffmpeg_decode(&stream)),
            ("FAAD2", faad_decode(&stream)),
        ] {
            let what = format!("{name}, {what}");
            assert_eq!(decoded.diagnostics, "", "{what}");
            assert_eq!(rate, fs, "{what}");
            assert_eq!(
                decoded.samples.len(),
                2 * 2 * FRAME_SAMPLES * frames,
                "{what}"
            );
            let (left, right) = (channel(&decoded.samples, 0), channel(&decoded.samples, 1));
            let decoded = stereo_image(
                &left[DELAY + skip..DELAY + end],
                &right[DELAY + skip..DELAY + end],
            );
            for ((o, d), ((k0, k1), _)) in original.iter().zip(&decoded).zip(REGIONS) {
                assert!(
                    (d.0 - o.0).abs() < 1.0,
                    "{what}, subbands {k0} to {k1}: IID {:.2} dB, the original's {:.2}",
                    d.0,
                    o.0
                );
            }
        }
    }
}

// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! AAC in MP4 files, as ffmpeg reads, decodes and seeks in them, and, of
//! HE-AAC, GStreamer presents them.

use std::f64::consts::TAU;

use chelys::aac::{Config, DELAY, Profile, Rate, SAMPLE_RATES};
use chelys::mp4::aac::encode::Encoder;
use chelys_conformance::{faad, ffmpeg, gstreamer};

/// A sweep from 100 Hz up, `len` samples at `sample_rate`, in each of
/// `channels`, interleaved, each channel's a little higher and quieter
/// than the one before: a signal that lines up with itself at one lag
/// only.
fn sweeps(sample_rate: u32, channels: usize, len: usize) -> Vec<f32> {
    let fs = f64::from(sample_rate);
    let top = (fs / 2.0).min(12_000.0);
    (0..len)
        .flat_map(|t| {
            (0..channels).map(move |c| {
                let from = 100.0 * (1.0 + 0.2 * c as f64);
                let rise = (top - from) / (2.0 * len as f64);
                let phase = TAU * (from + rise * t as f64) * t as f64 / fs;
                (0.4 / (1.0 + 0.1 * c as f64) * phase.sin()) as f32
            })
        })
        .collect()
}

fn config(sample_rate: u32, channels: usize, bits_per_second: u32) -> Config {
    Config::new(sample_rate, channels, Rate::Constant { bits_per_second })
}

/// The MP4 file of `pcm`, and the frames of its stream.
fn encode(config: Config, pcm: &[f32]) -> (Vec<u8>, u64) {
    let mut encoder = Encoder::new(config).unwrap();
    encoder.encode_interleaved(pcm).unwrap();
    let mut file = Vec::new();
    let finished = encoder.finish(&mut file).unwrap();
    (file, finished.frames)
}

/// A bitrate the sample rate and channels allow, near 1.5 bits a sample.
fn bitrate(sample_rate: u32, channels: usize) -> u32 {
    let ncc = if channels >= 6 {
        channels - 1
    } else {
        channels
    } as u32;
    3 * sample_rate / 2 * ncc
}

/// The lag, from `-max` to `max`, at which `output` lines up best with
/// `input`, channel 0 of `channels` interleaved: the square error of
/// `output[t + lag]` against `input[t]` is least, over up to 8192 samples
/// `t` that both have at every lag. A negative lag is an output that
/// starts late in the input.
fn lag(input: &[f32], output: &[f32], channels: usize, max: usize) -> isize {
    let channel = |pcm: &[f32]| -> Vec<f32> { pcm.iter().step_by(channels).copied().collect() };
    let (input, output) = (channel(input), channel(output));
    let span = max..input
        .len()
        .min(output.len())
        .saturating_sub(max)
        .min(max + 8192);
    assert!(!span.is_empty(), "too short to search lags of {max}");
    let error = |lag: isize| -> f64 {
        (span.clone())
            .map(|t| f64::from(input[t] - output[t.wrapping_add_signed(lag)]).powi(2))
            .sum()
    };
    let max = max as isize;
    (-max..=max)
        .min_by(|&a, &b| error(a).total_cmp(&error(b)))
        .unwrap()
}

/// Guards the helper: it finds a shift either way, and none where there
/// is none.
#[test]
fn lag_finds_an_output_early_or_late() {
    let channels = 2;
    let pcm = sweeps(8_000, channels, 8_000);
    for shift in [-1024isize, -1, 0, 1, 1024] {
        let output: Vec<f32> = if shift >= 0 {
            [vec![0.0; shift as usize * channels], pcm.clone()].concat()
        } else {
            pcm[shift.unsigned_abs() * channels..].to_vec()
        };
        assert_eq!(lag(&pcm, &output, channels, DELAY + 64), shift);
    }
}

/// ffmpeg reads the files at every sample rate, in mono and stereo, as
/// AAC LC of the input's channels and rate, and decodes each to exactly
/// the input's length, the input in place, early or late by no sample: the
/// edit list leaves out the [`DELAY`] samples before the input and the
/// padding after it, sample for sample what ffmpeg decodes from the frames
/// with the edit list ignored. At 88.2 and 96 kHz, whose `samplerate`
/// field cannot hold them, the file also gives them in a
/// `SamplingRateBox`.
#[test]
fn ffmpeg_decodes_mp4_files_to_the_input_at_every_sample_rate() {
    for sample_rate in SAMPLE_RATES {
        for channels in [1, 2] {
            let context = format!("{sample_rate} Hz, {channels} channels");
            let len = sample_rate as usize + 123;
            let pcm = sweeps(sample_rate, channels, len);
            let config = config(sample_rate, channels, bitrate(sample_rate, channels));
            let (file, frames) = encode(config, &pcm);
            let stream = ffmpeg::probe_mp4(&file);
            assert_eq!(stream.info.codec_name, "aac", "{context}");
            assert_eq!(stream.profile, "LC", "{context}");
            assert_eq!(stream.info.sample_rate, sample_rate, "{context}");
            assert_eq!(stream.info.channels, channels, "{context}");
            assert_eq!(stream.time_base, format!("1/{sample_rate}"), "{context}");
            assert_eq!(stream.duration_ts, len as u64, "{context}");
            let decoded = ffmpeg::decode_mp4(&file);
            assert_eq!(decoded.diagnostics, "", "{context}");
            assert_eq!(decoded.samples.len(), pcm.len(), "{context}");
            assert_eq!(
                lag(&pcm, &decoded.samples, channels, DELAY + 64),
                0,
                "{context}"
            );
            let all = ffmpeg::decode_mp4_ignoring_edits(&file);
            assert_eq!(all.diagnostics, "", "{context}");
            assert_eq!(
                all.samples.len(),
                frames as usize * 1024 * channels,
                "{context}"
            );
            let from = DELAY * channels;
            assert!(
                decoded.samples == all.samples[from..from + pcm.len()],
                "{context}"
            );
        }
    }
}

/// The edit list is all that ffmpeg trims: with it ignored, ffmpeg
/// decodes every sample of every frame, and with it applied, those from
/// the [`DELAY`]'th on, as many as the input has, sample for sample.
#[test]
fn ffmpeg_trims_the_delay_and_padding_by_the_edit_list() {
    for (sample_rate, channels) in [(44_100, 2), (48_000, 1), (8_000, 2)] {
        let context = format!("{sample_rate} Hz, {channels} channels");
        let len = 2 * sample_rate as usize + 500;
        let pcm = sweeps(sample_rate, channels, len);
        let config = config(sample_rate, channels, bitrate(sample_rate, channels));
        let (file, frames) = encode(config, &pcm);
        let all = ffmpeg::decode_mp4_ignoring_edits(&file);
        assert_eq!(all.diagnostics, "", "{context}");
        assert_eq!(
            all.samples.len(),
            frames as usize * 1024 * channels,
            "{context}"
        );
        let edited = ffmpeg::decode_mp4(&file);
        let from = DELAY * channels;
        assert!(
            edited.samples == all.samples[from..from + pcm.len()],
            "{context}"
        );
    }
}

/// ffmpeg reads the files of every channel configuration, in the layout
/// it gives the same configuration in ADTS, and decodes each to the
/// input's length; with perceptual noise substitution too.
#[test]
fn ffmpeg_decodes_mp4_files_of_every_channel_configuration() {
    let sample_rate = 48_000;
    for channels in [3, 4, 5, 6, 8] {
        for noise in [false, true] {
            let context = format!("{channels} channels, noise substitution {noise}");
            let len = sample_rate as usize / 2 + 7;
            let pcm = sweeps(sample_rate, channels, len);
            let bits_per_second = bitrate(sample_rate, channels) * 2 / 3;
            let config = config(sample_rate, channels, bits_per_second).noise_substitution(noise);
            let (file, _) = encode(config, &pcm);
            let mut adts = Vec::new();
            let mut encoder = chelys::aac::Encoder::new(config).unwrap();
            encoder.encode_interleaved(&pcm, &mut adts).unwrap();
            encoder.finish(&mut adts);
            let (layout, _) = ffmpeg::channel_layout_aac(&adts);
            let stream = ffmpeg::probe_mp4(&file);
            assert_eq!(stream.info.channels, channels, "{context}");
            assert_eq!(stream.channel_layout, layout, "{context}");
            assert_eq!(stream.duration_ts, len as u64, "{context}");
            let decoded = ffmpeg::decode_mp4(&file);
            assert_eq!(decoded.diagnostics, "", "{context}");
            assert_eq!(decoded.samples.len(), pcm.len(), "{context}");
        }
    }
}

/// ffmpeg seeks in the files to the sample asked for, and from the start
/// of the next frame on, decodes exactly what it decodes of the whole file.
/// Asked not to decode to the sample exactly (`-noaccurate_seek`), it
/// starts with the first sample of the frame that holds it, or of the frame
/// before, which the file's `roll` sample group has a reader decode first,
/// and decodes the same from the next frame on.
///
/// As observed, ffmpeg n9.1 starts its output at the sample asked for, but
/// from there to the next frame, it differs from the whole file's decode,
/// by up to 0.47 here; with `-noaccurate_seek`, it starts with the frame
/// that holds the sample, whose samples all differ: it starts decoding at
/// that frame, not at the one before. ffmpeg n9.0.2 started its output at
/// the next frame, and matched the whole file's decode from there.
#[test]
fn ffmpeg_seeks_in_mp4_files_and_decodes_exactly_from_the_next_frame() {
    let (sample_rate, channels) = (44_100, 2);
    let len = 3 * sample_rate as usize;
    let pcm = sweeps(sample_rate, channels, len);
    let (file, _) = encode(config(sample_rate, channels, 128_000), &pcm);
    let whole = ffmpeg::decode_mp4(&file).samples;
    for from in [0.5, 1.0, 1.37, 2.9] {
        let at = (from * f64::from(sample_rate)).round() as usize;
        // The frame that holds the sample, from the presentation's start,
        // which is the [`DELAY`]'th of the frames' samples.
        let frame = (at + DELAY) / 1024 * 1024 - DELAY;
        let next = frame + 1024;
        assert!((frame + 1..next).contains(&at), "{from} s");
        let seeked = ffmpeg::decode_mp4_seeking(&file, from);
        assert_eq!(seeked.diagnostics, "", "{from} s");
        let start = len - seeked.samples.len() / channels;
        assert!([at, next].contains(&start), "{from} s: from {start}");
        let after = &seeked.samples[(next - start) * channels..];
        assert!(*after == whole[next * channels..], "{from} s");
        let from_frame = ffmpeg::decode_mp4_from_seek_point(&file, from);
        assert_eq!(from_frame.diagnostics, "", "{from} s");
        let start = len - from_frame.samples.len() / channels;
        assert!(
            [frame - 1024, frame].contains(&start),
            "{from} s: from {start}"
        );
        let after = &from_frame.samples[(next - start) * channels..];
        assert!(*after == whole[next * channels..], "{from} s");
    }
}

/// ffmpeg decodes a file of no samples to none, and files a sample or so
/// either side of a frame's length to exactly their samples.
#[test]
fn ffmpeg_reads_empty_and_short_mp4_files() {
    let (sample_rate, channels) = (48_000, 1);
    for len in [0, 1, 2, 1023, 1024, 1025, 2047, 2048] {
        let pcm = sweeps(sample_rate, channels, len);
        let (file, frames) = encode(config(sample_rate, channels, 64_000), &pcm);
        assert_eq!(frames as usize, (len + DELAY).div_ceil(1024), "{len}");
        assert_eq!(ffmpeg::probe_mp4(&file).duration_ts, len as u64, "{len}");
        let decoded = ffmpeg::decode_mp4(&file);
        assert_eq!(decoded.diagnostics, "", "{len}");
        assert_eq!(decoded.samples.len(), len, "{len}");
    }
}

/// The mid of a stereo signal, interleaved, as one channel.
fn mid(pcm: &[f32]) -> Vec<f32> {
    pcm.chunks_exact(2).map(|s| s[0] + s[1]).collect()
}

/// Files of HE-AAC and HE-AAC v2 at sample rates from 16 to 48 kHz, of
/// sweeps below 6 kHz, which SBR rebuilds above AAC-LC's range: the
/// configuration, its stream's sample rate and channels, and its lag in
/// the output of the decoder that GStreamer's `qtdemux` reads with
/// `avdec_aac`, 1 at 44.1 kHz, as for AAC-LC (see `gstreamer`).
fn he_aac_cases() -> Vec<(Config, u32, usize, isize)> {
    let he = |sample_rate, channels, bits_per_second| {
        config(sample_rate, channels, bits_per_second).profile(Profile::He)
    };
    vec![
        (he(44_100, 2, 48_000), 44_100, 2, 1),
        (he(32_000, 1, 24_000), 32_000, 1, 0),
        (he(16_000, 2, 24_000), 16_000, 2, 0),
        (
            config(48_000, 2, 32_000).profile(Profile::HeV2),
            48_000,
            2,
            0,
        ),
        (
            config(44_100, 2, 24_000).profile(Profile::HeV2),
            44_100,
            2,
            1,
        ),
    ]
}

/// ffmpeg reads the files as HE-AAC or HE-AACv2 at the input's rate, in
/// two channels, as a decoder of the HE AAC v2 profile opens for a single
/// channel element with SBR, which may carry parametric stereo (ISO/IEC
/// 14496-3, clause 1.6.6.3): of mono, the same in both. It decodes each to
/// the input's length, in place: the
/// edit list leaves out the whole delay, 3587 samples, sample for sample
/// what ffmpeg decodes from the frames with the edit list ignored; and
/// GStreamer presents them as ffmpeg does, but for its sample at 44.1 kHz.
#[test]
fn ffmpeg_and_gstreamer_trim_the_he_aac_delay_by_the_edit_list() {
    for (config, sample_rate, channels, gstreamer_lag) in he_aac_cases() {
        let context = format!("{config:?}");
        let len = 2 * sample_rate as usize + 777;
        let pcm: Vec<f32> = (sweeps(sample_rate, 2, len).chunks_exact(2))
            .flat_map(|s| &s[..channels])
            .copied()
            .collect();
        let (file, frames) = encode(config, &pcm);
        let stream = ffmpeg::probe_mp4(&file);
        let profile = if channels == 2 && config == config.profile(Profile::HeV2) {
            "HE-AACv2"
        } else {
            "HE-AAC"
        };
        assert_eq!(stream.profile, profile, "{context}");
        assert_eq!(stream.info.sample_rate, sample_rate, "{context}");
        assert_eq!(stream.info.channels, 2, "{context}");
        assert_eq!(stream.time_base, format!("1/{sample_rate}"), "{context}");
        assert_eq!(stream.duration_ts, len as u64, "{context}");
        // The input as the decoders give it, in two channels.
        let pcm: Vec<f32> = if channels == 1 {
            pcm.iter().flat_map(|&x| [x, x]).collect()
        } else {
            pcm
        };
        let decoded = ffmpeg::decode_mp4(&file);
        assert_eq!(decoded.diagnostics, "", "{context}");
        assert_eq!(decoded.samples.len(), pcm.len(), "{context}");
        if channels == 1 {
            let same = (decoded.samples.chunks_exact(2)).all(|s| s[0] == s[1]);
            assert!(same, "{context}");
        }
        assert_eq!(
            lag(&mid(&pcm), &mid(&decoded.samples), 1, 4000),
            0,
            "{context}"
        );
        let all = ffmpeg::decode_mp4_ignoring_edits(&file);
        assert_eq!(all.diagnostics, "", "{context}");
        assert_eq!(all.samples.len(), frames as usize * 2048 * 2, "{context}");
        let from = 3587 * 2;
        assert!(
            decoded.samples == all.samples[from..from + pcm.len()],
            "{context}"
        );
        let gst = gstreamer::decode_mp4(&file);
        assert_eq!(gst.diagnostics, "", "{context}");
        assert_eq!(
            lag(&mid(&pcm), &mid(&gst.samples), 1, 4000),
            gstreamer_lag,
            "{context}"
        );
    }
}

/// `frames`, raw, each in an ADTS frame of AAC LC (ISO/IEC 14496-3, clause
/// 1.A.3.2), of `sampling_frequency_index` and `channel_configuration`: of
/// HE-AAC, those of its AAC LC, which signals SBR and PS implicitly.
fn adts(frames: &[Vec<u8>], sampling_frequency_index: u8, channel_configuration: u8) -> Vec<u8> {
    let mut stream = Vec::new();
    for frame in frames {
        let length = frame.len() + 7;
        // syncword, ID 0, layer 0, protection_absent 1, profile_ObjectType
        // 1 (AAC LC), private_bit, channel_configuration, original_copy,
        // home, the copyright bits, aac_frame_length, adts_buffer_fullness
        // 0x7ff, number_of_raw_data_blocks_in_frame 0.
        let header: u64 = (0xfff << 44)
            | (1 << 40)
            | (1 << 38)
            | (u64::from(sampling_frequency_index) << 34)
            | (u64::from(channel_configuration) << 30)
            | ((length as u64) << 13)
            | (0x7ff << 2);
        stream.extend_from_slice(&header.to_be_bytes()[1..]);
        stream.extend_from_slice(frame);
    }
    stream
}

/// ffmpeg and FAAD2 decode files of HE-AAC and HE-AAC v2 of a sample or
/// a few to exactly the input's length, as they do longer ones, and those
/// whose input ends anywhere in a frame: the stream ends 962 samples or
/// more past the input, a frame more, which may be wholly past it. ffmpeg
/// presents the input in place, sample for sample of the frames it decodes
/// with the edit list ignored, from the delay, 3587 samples, on. FAAD2
/// presents, sample for sample, the frames that it decodes in ADTS from
/// 962 samples later: it takes the delay of its SBR, 962 samples, out of
/// its output, as ISO/IEC 14496-3 asks (clause 1.6.7.2), so that it gives
/// the input 962 samples early, its first 962 samples left out and as many
/// of the padding after it.
#[test]
fn ffmpeg_and_faad_decode_short_he_aac_mp4_files_to_their_length() {
    use chelys::aac::{Encoder as Frames, Framing};
    // Of each, the sample rate, and the samplingFrequencyIndex and
    // channelConfiguration of its AAC LC.
    let cases = [
        (config(44_100, 2, 48_000).profile(Profile::He), 44_100, 7, 2),
        (
            config(48_000, 2, 32_000).profile(Profile::HeV2),
            48_000,
            6,
            1,
        ),
    ];
    for (config, sample_rate, index, channel_configuration) in cases {
        // The input's last sample at each end of a frame, 962 or 3009
        // samples before the stream's end, and in between.
        for len in [1, 2, 509, 510, 1595, 1596, 2557, 2558, 3 * 2048 + 1595] {
            let context = format!("{config:?}, {len} samples");
            let pcm = sweeps(sample_rate, 2, len);
            let (file, frames) = encode(config, &pcm);
            assert_eq!(
                frames as usize,
                (len + 3587 + 962).div_ceil(2048),
                "{context}"
            );
            let all = ffmpeg::decode_mp4_ignoring_edits(&file);
            assert_eq!(all.diagnostics, "", "{context}");
            assert_eq!(all.samples.len(), frames as usize * 2048 * 2, "{context}");
            let decoded = ffmpeg::decode_mp4(&file);
            assert_eq!(decoded.diagnostics, "", "{context}");
            assert_eq!(decoded.samples.len(), 2 * len, "{context}");
            let from = 3587 * 2;
            assert!(
                decoded.samples == all.samples[from..from + 2 * len],
                "{context}"
            );

            let mut raw = Frames::new(config.framing(Framing::Raw)).unwrap();
            let mut packets = Vec::new();
            let mut out = |frame: &[u8]| packets.push(frame.to_vec());
            raw.encode_interleaved(&pcm, &mut out).unwrap();
            raw.finish(&mut out);
            let all = faad::decode_aac(&adts(&packets, index, channel_configuration));
            assert_eq!(all.diagnostics, "", "{context}");
            assert_eq!(all.samples.len(), frames as usize * 2048 * 2, "{context}");
            let decoded = faad::decode_mp4(&file);
            assert_eq!(decoded.diagnostics, "", "{context}");
            assert_eq!(decoded.samples.len(), 2 * len, "{context}");
            let from = (3587 + 962) * 2;
            assert!(
                decoded.samples == all.samples[from..from + 2 * len],
                "{context}"
            );
        }
    }
}

/// ffmpeg seeks in a file of HE-AAC and decodes from where it seeks as
/// from the start, to within rounding, once it meets an SBR header: within
/// the pre-roll of 11 frames, which it does not decode before. Without
/// perceptual noise substitution, whose noise a decoder draws afresh.
#[test]
fn ffmpeg_seeks_in_he_aac_mp4_files() {
    let (sample_rate, channels) = (44_100, 2);
    let len = 4 * sample_rate as usize;
    let pcm = sweeps(sample_rate, channels, len);
    let config = config(sample_rate, channels, 48_000)
        .profile(Profile::He)
        .noise_substitution(false);
    let (file, _) = encode(config, &pcm);
    let whole = ffmpeg::decode_mp4(&file).samples;
    for from in [0.5, 1.0, 1.37, 2.9] {
        let seeked = ffmpeg::decode_mp4_seeking(&file, from);
        assert_eq!(seeked.diagnostics, "", "{from} s");
        let start = len - seeked.samples.len() / channels;
        let after = 11 * 2048 * channels;
        let most = (seeked.samples[after..].iter())
            .zip(&whole[start * channels + after..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(most < 1e-6, "{from} s: {most}");
    }
}

/// The frames of HE-AAC and HE-AAC v2, given as packets with their
/// `AudioSpecificConfig()`, the encoder's delay and its pre-roll, make the
/// MP4 file that chelys's own encoder makes of them but for its bitrates,
/// written whole and as fragments: ffmpeg decodes the files written whole,
/// and GStreamer the fragmented ones, to exactly what they decode from the
/// encoder's own, of the input's length.
#[test]
fn he_aac_packets_in_mp4_files_make_the_encoders_own_files() {
    use chelys::aac::{Encoder as Frames, Framing};
    use chelys::mp4::aac::encode::FragmentedEncoder;
    use chelys::mp4::{FragmentInfo, FragmentOptions, FragmentedWriter, Writer, aac};
    for (config, sample_rate, channels, _) in he_aac_cases() {
        let context = format!("{config:?}");
        let len = sample_rate as usize + 777;
        let pcm: Vec<f32> = (sweeps(sample_rate, 2, len).chunks_exact(2))
            .flat_map(|s| &s[..channels])
            .copied()
            .collect();
        let (own, _) = encode(config, &pcm);
        let mut frames = Frames::new(config.framing(Framing::Raw)).unwrap();
        let mut packets = Vec::new();
        let mut out = |frame: &[u8]| packets.push(frame.to_vec());
        frames.encode_interleaved(&pcm, &mut out).unwrap();
        let asc = frames.audio_specific_config();
        let delay = u32::try_from(frames.delay()).unwrap();
        let pre_roll = u16::try_from(frames.pre_roll()).unwrap();
        frames.finish(&mut out);
        let packets_config = aac::Config::from_audio_specific_config(&asc, Some(delay))
            .unwrap()
            .pre_roll(pre_roll);
        assert_eq!(packets_config.sample_rate(), sample_rate, "{context}");
        assert_eq!(packets_config.frame_samples(), 2048, "{context}");
        let mut writer = Writer::new(packets_config.clone());
        for packet in &packets {
            writer.push(packet).unwrap();
        }
        let mut file = Vec::new();
        writer.finish(Some(len as u64), &mut file).unwrap();
        assert_eq!(file.len(), own.len(), "{context}");
        let decoded = ffmpeg::decode_mp4(&file);
        assert_eq!(decoded.diagnostics, "", "{context}");
        assert_eq!(decoded.samples.len(), 2 * len, "{context}");
        assert!(
            decoded.samples == ffmpeg::decode_mp4(&own).samples,
            "{context}"
        );

        let options = || FragmentOptions::default().length(len as u64);
        let mut writer = FragmentedWriter::new(packets_config, options());
        let mut fragmented = writer.init_segment().to_vec();
        let mut out = |fragment: &[u8], _: FragmentInfo| fragmented.extend_from_slice(fragment);
        for packet in &packets {
            writer.push(packet, &mut out).unwrap();
        }
        writer.finish(&mut out).unwrap();
        let mut encoder = FragmentedEncoder::new(config, options()).unwrap();
        let mut own = encoder.init_segment().to_vec();
        let mut out = |fragment: &[u8], _: FragmentInfo| own.extend_from_slice(fragment);
        encoder.encode_interleaved(&pcm, &mut out).unwrap();
        encoder.finish(&mut out).unwrap();
        assert_eq!(fragmented.len(), own.len(), "{context}");
        let gst = gstreamer::decode_mp4(&fragmented);
        assert_eq!(gst.diagnostics, "", "{context}");
        assert!(
            gst.samples == gstreamer::decode_mp4(&own).samples,
            "{context}"
        );
    }
}

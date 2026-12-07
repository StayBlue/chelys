// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The public API: what it accepts, and that its ways of giving the same
//! input give the same stream.

use std::num::NonZeroU32;
use std::panic::{AssertUnwindSafe, catch_unwind};

use chelys_aac::{
    Config, ConfigError, DELAY, Encoder, Finished, FrameSink, Framing, NonFiniteSample, Profile,
    Rate, SAMPLE_RATES,
};

/// The channel counts the encoder takes.
const CHANNELS: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];

fn constant(bits_per_second: u32) -> Rate {
    Rate::Constant { bits_per_second }
}

/// A tone in each channel, interleaved.
fn pcm(len: usize, channels: usize) -> Vec<f64> {
    (0..len * channels)
        .map(|i| 0.5 * ((i / channels) as f64 * 0.05 + i as f64).sin())
        .collect()
}

fn encode_whole(config: Config, pcm: &[f64]) -> Vec<u8> {
    let mut encoder = Encoder::new(config).unwrap();
    let mut stream = Vec::new();
    encoder.encode_interleaved(pcm, &mut stream).unwrap();
    encoder.finish(&mut stream);
    stream
}

fn panics(f: impl FnOnce()) -> bool {
    catch_unwind(AssertUnwindSafe(f)).is_err()
}

#[test]
fn every_sample_rate_and_channel_count_is_taken() {
    for sample_rate in SAMPLE_RATES {
        for channels in CHANNELS {
            let config = Config::new(sample_rate, channels, constant(32_000 * channels as u32));
            assert_eq!(config.check(), Ok(()), "{sample_rate} Hz, {channels}");
            let encoder = Encoder::new(config).unwrap();
            assert_eq!(encoder.channels(), channels);
            assert_eq!(encoder.samples_per_frame(), 1024);
        }
    }
}

#[test]
fn errors_name_what_was_refused() {
    for sample_rate in [0, 7_350, 44_000, 192_000] {
        assert_eq!(
            Encoder::new(Config::new(sample_rate, 1, constant(64_000))).err(),
            Some(ConfigError::UnsupportedSampleRate { sample_rate })
        );
    }
    for channels in [0, 7, 9, usize::MAX] {
        assert_eq!(
            Encoder::new(Config::new(44_100, channels, constant(64_000))).err(),
            Some(ConfigError::UnsupportedChannels { channels })
        );
    }
    for bits_per_second in [0, 100, 1_000_000, u32::MAX] {
        let error = Encoder::new(Config::new(44_100, 1, constant(bits_per_second))).err();
        let Some(ConfigError::UnsupportedBitrate {
            bits_per_second: refused,
            min,
            max,
        }) = error
        else {
            panic!("{bits_per_second} bit/s gave {error:?}");
        };
        assert_eq!(refused, bits_per_second);
        assert!(min < 64_000 && 64_000 < max, "{min} to {max}");
        for edge in [min, max] {
            assert_eq!(Config::new(44_100, 1, constant(edge)).check(), Ok(()));
        }
        assert!(
            error
                .unwrap()
                .to_string()
                .contains(&format!("{min} to {max}"))
        );
    }
}

/// Raw frames lack the headers, so the lowest bitrate is lower; and in 7.1
/// they may be longer than the 4608 bytes an ADTS frame is kept to, so the
/// highest is higher.
#[test]
fn the_bitrate_range_depends_on_the_framing() {
    let range = |channels, framing| match Config::new(8_000, channels, constant(0))
        .framing(framing)
        .check()
    {
        Err(ConfigError::UnsupportedBitrate { min, max, .. }) => (min, max),
        other => panic!("{other:?}"),
    };
    for channels in [1, 6] {
        let (adts, raw) = (
            range(channels, Framing::Adts),
            range(channels, Framing::Raw),
        );
        assert!(raw.0 < adts.0);
        assert_eq!(raw.1, adts.1);
    }
    let (adts, raw) = (range(8, Framing::Adts), range(8, Framing::Raw));
    assert!(raw.0 < adts.0);
    assert_eq!((adts.1, raw.1), (287_937, 335_937));
}

#[test]
fn finishing_gives_the_counts() {
    let config = Config::new(32_000, 2, constant(96_000));
    for samples in [0, 1, 1023, 1024, 1025, 5000] {
        let mut encoder = Encoder::new(config).unwrap();
        let mut frames = Vec::new();
        let mut out = |frame: &[u8]| frames.push(frame.len());
        encoder
            .encode_interleaved(&pcm(samples, 2), &mut out)
            .unwrap();
        let finished = encoder.finish(&mut out);
        let (samples, delay) = (samples as u64, DELAY as u64);
        assert_eq!(finished.samples, samples);
        assert_eq!(finished.frames, (samples + delay).div_ceil(1024));
        assert_eq!(finished.frames, frames.len() as u64);
        assert_eq!(finished.frames * 1024, delay + samples + finished.padding);
        assert!(finished.padding < 1024);
    }
}

/// Interleaved and planar input, of every sample type, give one stream,
/// however the input is divided between calls.
#[test]
fn every_form_of_the_same_input_gives_the_same_stream() {
    for framing in [Framing::Adts, Framing::Raw] {
        let config = Config::new(22_050, 2, constant(64_000)).framing(framing);
        // Values every sample type holds exactly: multiples of 2^-15.
        let input: Vec<f64> = pcm(9_000, 2)
            .into_iter()
            .map(|x| (x * 32_768.0).round() / 32_768.0)
            .collect();
        let whole = encode_whole(config, &input);

        for frames in [1, 377, 1024, 4801] {
            let mut encoder = Encoder::new(config).unwrap();
            let mut stream = Vec::new();
            encoder
                .encode_interleaved::<f64, _>(&[], &mut stream)
                .unwrap();
            for (i, part) in input.chunks(2 * frames).enumerate() {
                match i % 3 {
                    0 => encoder.encode_interleaved(part, &mut stream).unwrap(),
                    1 => {
                        let part: Vec<f32> = part.iter().map(|&x| x as f32).collect();
                        encoder.encode_interleaved(&part, &mut stream).unwrap();
                    }
                    _ => {
                        let part: Vec<i16> = part.iter().map(|&x| (x * 32_768.0) as i16).collect();
                        encoder.encode_interleaved(&part, &mut stream).unwrap();
                    }
                }
            }
            encoder.finish(&mut stream);
            assert!(stream == whole, "{framing:?}, interleaved by {frames}");
        }

        let left: Vec<f64> = input.iter().copied().step_by(2).collect();
        let right: Vec<f64> = input.iter().copied().skip(1).step_by(2).collect();
        let mut encoder = Encoder::new(config).unwrap();
        let mut stream = Vec::new();
        for (from, to) in [(0, 0), (0, 10), (10, 3000), (3000, 3001), (3001, 9000)] {
            encoder
                .encode_planar(&[&left[from..to], &right[from..to]], &mut stream)
                .unwrap();
        }
        encoder.finish(&mut stream);
        assert!(stream == whole, "{framing:?}, planar");
    }
}

/// Input of more channels than two gives one stream however it is divided
/// between calls, interleaved or planar.
#[test]
fn every_division_of_multichannel_input_gives_the_same_stream() {
    for channels in CHANNELS.into_iter().filter(|&c| c > 2) {
        let config = Config::new(32_000, channels, constant(48_000 * channels as u32));
        let input = pcm(6_000, channels);
        let whole = encode_whole(config, &input);
        for frames in [1, 700, 2048] {
            let mut encoder = Encoder::new(config).unwrap();
            let mut stream = Vec::new();
            for part in input.chunks(channels * frames) {
                encoder.encode_interleaved(part, &mut stream).unwrap();
            }
            encoder.finish(&mut stream);
            assert!(stream == whole, "{channels} channels, by {frames}");
        }
        let planar: Vec<Vec<f64>> = (0..channels)
            .map(|c| input.iter().copied().skip(c).step_by(channels).collect())
            .collect();
        let mut encoder = Encoder::new(config).unwrap();
        let mut stream = Vec::new();
        for (from, to) in [(0, 1), (1, 1500), (1500, 6000)] {
            let parts: Vec<&[f64]> = planar.iter().map(|c| &c[from..to]).collect();
            encoder.encode_planar(&parts, &mut stream).unwrap();
        }
        encoder.finish(&mut stream);
        assert!(stream == whole, "{channels} channels, planar");
    }
}

/// Samples far beyond full scale are clamped.
#[test]
fn samples_far_beyond_full_scale_are_clamped() {
    let config = Config::new(32_000, 1, constant(64_000));
    let loud: Vec<f64> = pcm(4_000, 1).iter().map(|&x| x * 1e12).collect();
    let clamped: Vec<f64> = loud.iter().map(|&x| x.clamp(-65_536.0, 65_536.0)).collect();
    assert!(encode_whole(config, &loud) == encode_whole(config, &clamped));
}

#[derive(Clone, Copy, Debug)]
enum Layout {
    Interleaved,
    Planar,
}

const LAYOUTS: [Layout; 2] = [Layout::Interleaved, Layout::Planar];

/// Encodes interleaved `input` in `layout`.
fn encode<O: FrameSink + ?Sized>(
    encoder: &mut Encoder,
    layout: Layout,
    input: &[f64],
    out: &mut O,
) -> Result<(), NonFiniteSample> {
    match layout {
        Layout::Interleaved => encoder.encode_interleaved(input, out),
        Layout::Planar => {
            let channels = encoder.channels();
            let planar: Vec<Vec<f64>> = (0..channels)
                .map(|c| input.iter().copied().skip(c).step_by(channels).collect())
                .collect();
            let slices: Vec<&[f64]> = planar.iter().map(Vec::as_slice).collect();
            encoder.encode_planar(&slices, out)
        }
    }
}

fn position(error: NonFiniteSample) -> (usize, usize) {
    (error.channel, error.sample)
}

/// A call with a sample that is not a number, or an infinite one, is
/// refused whole, though frames before the sample are complete: the sink
/// is given nothing.
#[test]
fn a_sample_not_finite_is_refused_before_any_frame_is_given() {
    let config = Config::new(32_000, 2, constant(96_000));
    for layout in LAYOUTS {
        for refused in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut input = pcm(3_000, 2);
            input[2 * 2_500 + 1] = refused;
            let mut encoder = Encoder::new(config).unwrap();
            let mut calls = 0;
            let error = encode(&mut encoder, layout, &input, &mut |_: &[u8]| calls += 1);
            assert_eq!(position(error.unwrap_err()), (1, 2_500));
            assert_eq!(calls, 0, "{layout:?}, {refused}");

            let mut stream = Vec::new();
            encode(&mut encoder, layout, &pcm(3_000, 2), &mut stream).unwrap();
            assert!(!stream.is_empty());
            let given = stream.clone();
            let error = encode(&mut encoder, layout, &input, &mut stream);
            assert_eq!(position(error.unwrap_err()), (1, 2_500));
            assert!(stream == given, "{layout:?}, {refused}");
        }
    }
}

/// Of several samples that are not finite, both layouts name the first to
/// be played, and of those played at once the one of the lowest channel.
#[test]
fn the_first_sample_not_finite_is_named() {
    let config = Config::new(32_000, 3, constant(144_000));
    let mut input = pcm(3_000, 3);
    for (channel, sample) in [(0, 2_000), (2, 1_500), (1, 1_500), (0, 2_999)] {
        input[3 * sample + channel] = f64::NAN;
    }
    for layout in LAYOUTS {
        let mut encoder = Encoder::new(config).unwrap();
        let error = encode(&mut encoder, layout, &input, &mut Vec::new());
        assert_eq!(position(error.unwrap_err()), (1, 1_500), "{layout:?}");
    }
}

/// A refused call leaves the encoder as it was, the bytes queued for data
/// streams with it: the stream goes on, or is finished, as if the call had
/// not been made, and the samples, made finite, may be given again.
#[test]
fn a_refused_call_leaves_the_encoder_as_it_was() {
    let config = Config::new(32_000, 2, constant(96_000)).data_stream_bytes_per_frame(16);
    let a = pcm(2_500, 2);
    let b: Vec<f64> = pcm(3_000, 2).iter().map(|x| -x).collect();
    let mut refused = pcm(2_000, 2);
    refused[2 * 1_500 + 1] = f64::INFINITY;
    let cleaned: Vec<f64> = (refused.iter())
        .map(|&x| if x.is_finite() { x } else { 0.0 })
        .collect();

    // Encodes the calls in turn, each refused one's refusal checked.
    let stream = |layout, calls: &[&[f64]]| -> (Vec<u8>, Finished) {
        let mut encoder = Encoder::new(config).unwrap();
        encoder.push_data_stream(&[0x55; 1_000]);
        let mut stream = Vec::new();
        for &input in calls {
            if input.iter().all(|x| x.is_finite()) {
                encode(&mut encoder, layout, input, &mut stream).unwrap();
            } else {
                let (given, pending) = (stream.clone(), encoder.data_stream_pending());
                assert!(pending > 0);
                encode(&mut encoder, layout, input, &mut stream).unwrap_err();
                assert!(stream == given);
                assert_eq!(encoder.data_stream_pending(), pending);
            }
        }
        let finished = encoder.finish(&mut stream);
        (stream, finished)
    };
    for layout in LAYOUTS {
        assert!(
            stream(layout, &[&a, &refused]) == stream(layout, &[&a]),
            "{layout:?}, finished"
        );
        assert!(
            stream(layout, &[&a, &refused, &b]) == stream(layout, &[&a, &b]),
            "{layout:?}, skipped"
        );
        assert!(
            stream(layout, &[&a, &refused, &cleaned, &b]) == stream(layout, &[&a, &cleaned, &b]),
            "{layout:?}, cleaned"
        );
    }
}

/// Input that is not whole sample frames, or not a slice of one length per
/// channel, is refused.
#[test]
fn input_must_be_whole_sample_frames() {
    let config = Config::new(48_000, 2, constant(128_000));
    let encoder = || Encoder::new(config).unwrap();
    let mut out = Vec::new();
    assert!(panics(|| {
        let _ = encoder().encode_interleaved(&[0.0f32; 3], &mut out);
    }));
    assert!(panics(|| {
        let _ = encoder().encode_planar(&[&[0.0f32; 4][..]], &mut out);
    }));
    let three: [&[f32]; 3] = [&[0.0; 4], &[0.0; 4], &[0.0; 4]];
    assert!(panics(|| {
        let _ = encoder().encode_planar(&three, &mut out);
    }));
    assert!(panics(|| {
        let _ = encoder().encode_planar(&[&[0.0f32; 4][..], &[0.0; 5]], &mut out);
    }));
    assert!(out.is_empty());
}

#[test]
fn every_sample_type_is_taken() {
    let config = Config::new(44_100, 1, constant(64_000));
    let mut encoder = Encoder::new(config).unwrap();
    let mut stream = Vec::new();
    encoder
        .encode_interleaved(&[i16::MIN, i16::MAX], &mut stream)
        .unwrap();
    encoder
        .encode_interleaved(&[f32::MAX, f32::MIN_POSITIVE], &mut stream)
        .unwrap();
    encoder
        .encode_planar(&[&[-1e300, 1e-300][..]], &mut stream)
        .unwrap();
    assert_eq!(encoder.finish(&mut stream).samples, 6);
}

/// One `AudioSpecificConfig()` per sample rate and channel count, with its
/// `samplingFrequencyIndex` and `channelConfiguration`.
#[test]
fn the_audio_specific_config_names_the_stream() {
    for (index, sample_rate) in SAMPLE_RATES.into_iter().enumerate() {
        // 8 channels are channelConfiguration 7.
        for (channels, value) in CHANNELS.into_iter().zip([1, 2, 3, 4, 5, 6, 7]) {
            let config = Config::new(sample_rate, channels, constant(16_000 * channels as u32));
            let asc = Encoder::new(config).unwrap().audio_specific_config();
            let bits = u16::from_be_bytes([asc[0], asc[1]]);
            assert_eq!(asc.len(), 2);
            assert_eq!(bits >> 11, 2, "audioObjectType");
            assert_eq!(usize::from((bits >> 7) & 0xF), index);
            assert_eq!((bits >> 3) & 0xF, value);
            assert_eq!(bits & 0b111, 0);
        }
    }
}

#[test]
fn an_encoder_can_move_between_threads() {
    fn send<T: Send>() {}
    send::<Encoder>();
}

/// No input at the edges of what the encoder takes makes it panic, at
/// any sample rate, channel count or bitrate: square waves at full scale
/// and at the clamp, the highest frequency at the clamp, noise beyond it,
/// full-scale DC and silence, at the lowest and highest bitrates, in every
/// channel, and of more than two channels, each channel a different one of
/// them, at the lowest, a middle and the highest sample rate.
#[test]
fn inputs_at_the_edges_encode_at_every_rate() {
    let len = 3 * 1024;
    let square: Vec<f64> = (0..len)
        .map(|t| if (t / 41) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let mut state = 1u64;
    let noise: Vec<f64> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1e12
        })
        .collect();
    let signals = [
        square.clone(),
        square.iter().map(|x| x * 65_536.0).collect(),
        (0..len)
            .map(|t| if t % 2 == 0 { 1e9 } else { -1e9 })
            .collect(),
        noise,
        vec![1.0; len],
        vec![0.0; len],
    ];
    for sample_rate in SAMPLE_RATES {
        let multichannel = [8_000, 48_000, 96_000].contains(&sample_rate);
        for channels in CHANNELS.into_iter().filter(|&c| c <= 2 || multichannel) {
            let Err(ConfigError::UnsupportedBitrate { min, max, .. }) =
                Config::new(sample_rate, channels, constant(0)).check()
            else {
                panic!("0 bit/s is refused");
            };
            for bits_per_second in [min, max] {
                let config = Config::new(sample_rate, channels, constant(bits_per_second));
                for (i, signal) in signals.iter().enumerate() {
                    let interleaved: Vec<f64> = if channels <= 2 {
                        (signal.iter())
                            .flat_map(|&x| std::iter::repeat_n(x, channels))
                            .collect()
                    } else {
                        (0..len)
                            .flat_map(|t| (0..channels).map(move |c| (t, c)))
                            .map(|(t, c)| signals[(i + c) % signals.len()][t])
                            .collect()
                    };
                    encode_whole(config, &interleaved);
                }
            }
        }
    }
}

/// The sample rates of HE-AAC and HE-AAC v2.
const SBR_SAMPLE_RATES: [u32; 6] = [48_000, 44_100, 32_000, 24_000, 22_050, 16_000];

fn he(sample_rate: u32, channels: usize, bits_per_second: u32) -> Config {
    Config::new(sample_rate, channels, constant(bits_per_second)).profile(Profile::He)
}

fn he_v2(sample_rate: u32, bits_per_second: u32) -> Config {
    Config::new(sample_rate, 2, constant(bits_per_second)).profile(Profile::HeV2)
}

#[test]
fn he_aac_codes_frames_of_twice_the_samples_a_fixed_delay_late() {
    for (config, sample_rate) in [
        (he(44_100, 2, 48_000), 44_100),
        (he(32_000, 1, 24_000), 32_000),
        (he(48_000, 6, 160_000), 48_000),
        (he_v2(44_100, 32_000), 44_100),
    ] {
        for samples in [0, 1, 509, 510, 1595, 1596, 2047, 2048, 5000] {
            let mut encoder = Encoder::new(config).unwrap();
            assert_eq!(encoder.samples_per_frame(), 2048);
            assert_eq!(encoder.delay(), 3587);
            assert_eq!(encoder.sample_rate(), sample_rate);
            let channels = encoder.channels();
            let mut frames = 0;
            let mut out = |_: &[u8]| frames += 1;
            encoder
                .encode_interleaved(&pcm(samples, channels), &mut out)
                .unwrap();
            let finished = encoder.finish(&mut out);
            let samples = samples as u64;
            assert_eq!(finished.samples, samples);
            assert_eq!(finished.frames, frames);
            assert_eq!(finished.frames * 2048, 3587 + samples + finished.padding);
            assert!(
                (962..962 + 2048).contains(&finished.padding),
                "{config:?}, {samples}"
            );
        }
    }
    let lc = Encoder::new(Config::new(44_100, 2, constant(48_000))).unwrap();
    assert_eq!((lc.samples_per_frame(), lc.delay()), (1024, DELAY));
}

#[test]
fn he_aac_is_refused_where_it_cannot_code() {
    for sample_rate in [8_000, 11_025, 12_000, 64_000, 88_200, 96_000] {
        for profile in [Profile::He, Profile::HeV2] {
            let config = Config::new(sample_rate, 2, constant(32_000)).profile(profile);
            assert_eq!(
                config.check(),
                Err(ConfigError::ProfileSampleRate {
                    profile,
                    sample_rate
                })
            );
        }
    }
    for channels in [1, 3, 6, 8] {
        let config = Config::new(44_100, channels, constant(32_000)).profile(Profile::HeV2);
        assert_eq!(
            config.check(),
            Err(ConfigError::ProfileChannels {
                profile: Profile::HeV2,
                channels
            })
        );
    }
    for rate in [
        Rate::Variable {
            noise_offset_db: 0.0,
        },
        Rate::Quality { level: 50 },
    ] {
        for profile in [Profile::He, Profile::HeV2] {
            let config = Config::new(44_100, 2, rate).profile(profile);
            assert_eq!(config.check(), Err(ConfigError::ProfileRate { profile }));
        }
    }
    assert_eq!(
        he(44_100, 2, 48_000).data_stream_bytes_per_frame(1).check(),
        Err(ConfigError::DataStreamTooLong {
            bytes_per_frame: 1,
            max: 0
        })
    );
    assert!(
        ConfigError::ProfileChannels {
            profile: Profile::HeV2,
            channels: 1
        }
        .to_string()
        .contains("HE-AAC v2")
    );
}

/// The range of bitrates an error gives is the one taken: its least and
/// most taken, a bit per second beyond either refused.
#[test]
fn he_aac_gives_its_bitrate_range() {
    for sample_rate in SBR_SAMPLE_RATES {
        let configs = |bits| {
            [
                he(sample_rate, 1, bits),
                he(sample_rate, 2, bits),
                he(sample_rate, 6, bits),
                he_v2(sample_rate, bits),
                he(sample_rate, 2, bits).noise_substitution(false),
            ]
        };
        for (i, config) in configs(1).into_iter().enumerate() {
            let Err(ConfigError::UnsupportedBitrate { min, max, .. }) = config.check() else {
                panic!("{config:?} taken");
            };
            let [below, low, high, above] =
                [min - 1, min, max, max + 1].map(|bits| configs(bits)[i]);
            assert_eq!(low.check(), Ok(()), "{low:?}");
            assert_eq!(high.check(), Ok(()), "{high:?}");
            for refused in [below, above] {
                assert!(
                    matches!(refused.check(), Err(ConfigError::UnsupportedBitrate { .. })),
                    "{refused:?}"
                );
            }
            assert!(Encoder::new(low).is_ok() && Encoder::new(high).is_ok());
        }
    }
}

#[test]
fn he_aac_noise_substitution_is_on_by_default() {
    let input = pcm(20_000, 2);
    let stream = |config: Config| encode_whole(config, &input);
    let default = stream(he(44_100, 2, 32_000));
    assert_eq!(
        default,
        stream(he(44_100, 2, 32_000).noise_substitution(true))
    );
    assert_ne!(
        default,
        stream(he(44_100, 2, 32_000).noise_substitution(false))
    );
    let lc = Config::new(44_100, 2, constant(32_000));
    assert_eq!(stream(lc), stream(lc.noise_substitution(false)));
}

/// The configuration names SBR, or PS, then AAC LC, at half the sample
/// rate and with the channels of AAC LC, and the sample rate of the output
/// (ISO/IEC 14496-3, Table 1.19).
#[test]
fn the_audio_specific_config_names_sbr_and_ps() {
    for (index, sample_rate) in SAMPLE_RATES.into_iter().enumerate() {
        if !SBR_SAMPLE_RATES.contains(&sample_rate) {
            continue;
        }
        let core_index = SAMPLE_RATES
            .iter()
            .position(|&r| r == sample_rate / 2)
            .unwrap();
        for (config, aot, channel_configuration) in [
            (he(sample_rate, 1, 24_000), 5, 1),
            (he(sample_rate, 2, 48_000), 5, 2),
            (he(sample_rate, 6, 160_000), 5, 6),
            (he_v2(sample_rate, 24_000), 29, 1),
        ] {
            let asc = Encoder::new(config).unwrap().audio_specific_config();
            assert_eq!(asc.len(), 4);
            let bits = u32::from_be_bytes([asc[0], asc[1], asc[2], asc[3]]);
            let field = |from: u32, len: u32| (bits >> (32 - from - len)) & ((1 << len) - 1);
            assert_eq!(field(0, 5), aot, "audioObjectType");
            assert_eq!(field(5, 4) as usize, core_index, "samplingFrequencyIndex");
            assert_eq!(field(9, 4), channel_configuration);
            assert_eq!(
                field(13, 4) as usize,
                index,
                "extensionSamplingFrequencyIndex"
            );
            assert_eq!(field(17, 5), 2, "audioObjectType");
            assert_eq!(field(22, 10), 0);
        }
    }
}

/// Frames that a decoder can start at are taken under every profile; in
/// AAC-LC they change nothing, and without a period, or with one longer
/// than the stream, nothing under HE-AAC and HE-AAC v2 either, while a
/// shorter period changes their streams.
#[test]
fn independent_frames_are_taken_under_every_profile() {
    let lc = Config::new(44_100, 2, constant(128_000));
    for config in [
        lc,
        he(44_100, 1, 24_000),
        he(44_100, 2, 48_000),
        he_v2(44_100, 32_000),
    ] {
        let input = pcm(44_100 * 2, Encoder::new(config).unwrap().channels());
        let plain = encode_whole(config, &input);
        assert_eq!(config.independent_frames_every(None), config);
        for samples in [1, 1000, 30_000, 264_600, u32::MAX] {
            let config = config.independent_frames_every(NonZeroU32::new(samples));
            assert_eq!(config.check(), Ok(()));
            let stream = encode_whole(config, &input);
            // Two seconds: 44 frames under HE-AAC, from frame 0 to 43.
            if config == lc.independent_frames_every(NonZeroU32::new(samples)) || samples > 90_000 {
                assert!(stream == plain, "{config:?}");
            } else {
                assert!(stream != plain, "{config:?}");
            }
        }
    }
}

/// The pre-roll is 1 frame in AAC-LC, whatever the period; under HE-AAC and
/// HE-AAC v2, 2 where every frame carries the headers, with a period of at
/// most 2048 samples, and 11 otherwise.
#[test]
fn pre_roll_follows_the_period() {
    let lc = Config::new(44_100, 2, constant(128_000));
    let he = [
        he(44_100, 1, 24_000),
        he(44_100, 2, 48_000),
        he_v2(44_100, 32_000),
    ];
    let pre_roll = |config: Config, samples| {
        let config = config.independent_frames_every(NonZeroU32::new(samples));
        Encoder::new(config).unwrap().pre_roll()
    };
    for samples in [0, 1, 1000, 2047, 2048, 2049, 4096, 264_600] {
        assert_eq!(pre_roll(lc, samples), 1, "{samples}");
        for config in he {
            let expected = match samples {
                1..=2048 => 2,
                _ => 11,
            };
            assert_eq!(pre_roll(config, samples), expected, "{config:?}, {samples}");
        }
    }
}

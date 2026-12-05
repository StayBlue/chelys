// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! A stream of AAC-LC with SBR (ISO/IEC 14496-3, 4.B.18.1, Figure
//! 4.B.15): PCM at the SBR tool's sampling frequency, downsampled to half
//! of it for the AAC core, each frame's elements followed by their SBR
//! payloads.
//!
//! In ADTS, the stream is signalled implicitly (1.6.5.2): its headers are
//! those of the AAC core, at half the sampling frequency, and a decoder of
//! the HE AAC profile finds the SBR payloads in its frames.

use super::bitstream::Header;
use super::encoder::{ElementEncoder, SUBBAND_SAMPLES};
use super::frequency::{BandError, BandTables};
use super::qmf::DOWNSAMPLER_DELAY;
use crate::stream::{FRAME_SAMPLES, FrameSink, StreamConfig, StreamEncoder, StreamEnd};

/// The samples by which a decoder's output lags the encoder's input, at
/// the SBR tool's sampling frequency: those of the downsampler
/// ([`DOWNSAMPLER_DELAY`]), of the AAC core ([`DELAY`] of its samples, twice
/// as many of the output's), and of the decoder's QMF banks
/// ([`DECODER_DELAY`]).
///
/// [`DELAY`]: crate::DELAY
pub const DELAY: usize = DOWNSAMPLER_DELAY + 2 * crate::DELAY + DECODER_DELAY;

/// The samples by which the decoder's QMF banks delay the AAC core's
/// output, at the SBR tool's sampling frequency: its analysis bank's
/// window, the low band's delay by `tHFGen - tHFAdj` subband samples, and
/// its synthesis bank's window (4.6.18.5, Figure 4.47).
///
/// Settled by decoding with ffmpeg and FAAD2 (black box): the output of
/// both lags the input by [`DELAY`], 3587 samples, at each SBR sampling
/// frequency, in mono and stereo, for input that starts on an even sample
/// and on an odd one; `ffmpeg_decodes_sbr_at_twice_the_core_rate_in_time`
/// and `faad_decodes_sbr_at_twice_the_core_rate_in_time` in
/// `chelys-conformance`'s `aac_sbr`.
pub const DECODER_DELAY: usize = 962;

/// Encodes a stream of AAC-LC with SBR from PCM as it arrives, a frame for
/// each 2048 samples of each channel.
pub struct SbrStreamEncoder {
    core: StreamEncoder,
    header: Header,
    bands: BandTables,
    elements: Vec<ElementEncoder>,
    /// Each channel's samples not yet analyzed, fewer than
    /// [`SUBBAND_SAMPLES`].
    pending: Vec<Vec<f64>>,
    /// Each channel's samples at half the sampling frequency not yet given
    /// to the core.
    core_pending: Vec<Vec<f64>>,
    /// The frames whose SBR payloads are queued.
    queued: u64,
    /// The samples each channel was given.
    samples: u64,
    /// The samples at half the sampling frequency given to the core.
    core_samples: u64,
}

impl SbrStreamEncoder {
    /// A stream of the AAC core `core`, at half the sampling frequency, and
    /// SBR with `header`; or why the header's fields give no frequency
    /// band tables that meet the requirements of 4.6.18.3.6.
    ///
    /// # Panics
    ///
    /// If the core's configuration is not
    /// [valid](StreamConfig::is_valid).
    pub fn new(core: StreamConfig, header: Header) -> Result<Self, BandError> {
        let fs_sbr = 2 * core.sampling_frequency.hz();
        let bands = BandTables::new(fs_sbr, header.bands)?;
        let kinds = core.channel_configuration.elements();
        let channels = core.channel_configuration.channels();
        // The core codes no line above kx's: the decoder replaces the
        // subbands from kx up, each of 32 lines of 1024 (4.6.18.5).
        let core = StreamEncoder::new(core).with_line_limit(32 * bands.kx());
        Ok(Self {
            core,
            header,
            bands,
            elements: kinds
                .iter()
                .map(|&kind| ElementEncoder::new(kind))
                .collect(),
            pending: vec![Vec::with_capacity(SUBBAND_SAMPLES); channels],
            core_pending: vec![Vec::new(); channels],
            queued: 0,
            samples: 0,
            core_samples: 0,
        })
    }

    /// The frequency band tables of the header.
    pub fn bands(&self) -> &BandTables {
        &self.bands
    }

    /// The sampling frequency of the input and of the decoded output, in
    /// Hz: twice the core's.
    pub fn sample_rate(&self) -> u32 {
        2 * self.core.sample_rate()
    }

    /// Takes `channels`, the next samples of each channel at full scale
    /// 1.0, in the order of the elements that carry them, and gives `out`
    /// the frames they complete.
    ///
    /// # Panics
    ///
    /// If there is not one slice for each channel, all of one length: a
    /// caller's error.
    pub fn encode<O: FrameSink + ?Sized>(&mut self, channels: &[&[f64]], out: &mut O) {
        assert_eq!(channels.len(), self.pending.len(), "one slice per channel");
        let len = channels[0].len();
        assert!(
            channels.iter().all(|c| c.len() == len),
            "every channel has the same number of samples"
        );
        let mut at = 0;
        while at < len {
            let take = (SUBBAND_SAMPLES - self.pending[0].len()).min(len - at);
            for (pending, channel) in self.pending.iter_mut().zip(channels) {
                pending.extend_from_slice(&channel[at..at + take]);
            }
            at += take;
            if self.pending[0].len() == SUBBAND_SAMPLES {
                self.analyze_pending();
            }
        }
        self.samples += len as u64;
        self.queue_ready();
        self.code(out);
    }

    /// Analyzes the pending block of [`SUBBAND_SAMPLES`] of each channel.
    fn analyze_pending(&mut self) {
        let kx = self.bands.kx();
        let mut c = 0;
        for element in &mut self.elements {
            let n = element.kind().channels();
            let input: Vec<&[f64]> = self.pending[c..c + n].iter().map(Vec::as_slice).collect();
            element.push(&input, kx, &mut self.core_pending[c..c + n]);
            c += n;
        }
        for pending in &mut self.pending {
            pending.clear();
        }
    }

    /// Queues the SBR payloads of the frames that can be estimated.
    fn queue_ready(&mut self) {
        while self.elements.iter().all(|e| e.ready(self.queued)) {
            let send = self.queued % super::encoder::HEADER_INTERVAL == 0;
            let payloads = (self.elements.iter_mut())
                .map(|e| e.frame(self.queued, &self.header, &self.bands, send))
                .collect();
            self.core.push_sbr(payloads);
            self.queued += 1;
        }
    }

    /// Gives the core the samples at half the sampling frequency made.
    fn code<O: FrameSink + ?Sized>(&mut self, out: &mut O) {
        let channels: Vec<&[f64]> = self.core_pending.iter().map(Vec::as_slice).collect();
        let len = channels[0].len();
        if len == 0 {
            return;
        }
        // Each frame's SBR payloads are queued before the core codes it:
        // the core codes frame n once it has the core samples of block n +
        // 1, from the subband samples up to 32 * (n + 2) - 1, past the
        // last that frame n's payloads are estimated from.
        self.core.encode(&channels, out);
        self.core_samples += len as u64;
        for pending in &mut self.core_pending {
            pending.clear();
        }
    }

    /// Ends the stream: pads the input with silence, so that the decoded
    /// output holds all of it, [`DELAY`] samples late, and gives `out` the
    /// frames left.
    pub fn finish<O: FrameSink + ?Sized>(mut self, out: &mut O) -> StreamEnd {
        // Frames enough for the decoded output to hold the input.
        let frames = (self.samples + DELAY as u64).div_ceil(2 * FRAME_SAMPLES as u64);
        // The core codes ceil((core samples + its DELAY) / 1024) frames:
        // give it silence for those frames, the last sample of the input
        // reaching it through the downsampler among them.
        let core_needed = (frames - 1) * FRAME_SAMPLES as u64;
        while self.core_samples + (self.core_pending[0].len() as u64) < core_needed
            || !self.pending[0].is_empty()
        {
            let zeros = vec![0.0; SUBBAND_SAMPLES - self.pending[0].len()];
            for pending in &mut self.pending {
                pending.extend_from_slice(&zeros);
            }
            self.analyze_pending();
        }
        let core_total = self.core_samples + self.core_pending[0].len() as u64;
        let core_frames = (core_total + crate::DELAY as u64).div_ceil(FRAME_SAMPLES as u64);
        debug_assert!(core_frames >= frames);
        // The SBR payloads of every frame the core codes, from silence past
        // what the core is given.
        while self.queued < core_frames {
            self.queue_ready();
            if self.queued < core_frames {
                for element in &mut self.elements {
                    element.push_silence();
                }
            }
        }
        self.code(out);
        self.core.finish(out)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;
    use crate::channel_configuration::ChannelConfiguration;
    use crate::config::Framing;
    use crate::noiseless::decoder::IcsInfo;
    use crate::rate::Control;
    use crate::raw_data_block::decoder::{adts_frame, raw_data_block};
    use crate::sampling_frequency::SamplingFrequency;
    use crate::sbr::bitstream::ElementData;
    use crate::sbr::decoder::{extension_payload, values};
    use crate::sbr::encoder::HEADER_INTERVAL;
    use crate::sbr::envelope::time_reference;
    use crate::sbr::frequency::BandParameters;
    use crate::scalefactor_bands::Transform;

    fn header() -> Header {
        Header::new(
            BandParameters {
                start_freq: 5,
                stop_freq: 9,
                freq_scale: BandParameters::DEFAULT_FREQ_SCALE,
                alter_scale: BandParameters::DEFAULT_ALTER_SCALE,
                xover_band: 0,
                noise_bands: BandParameters::DEFAULT_NOISE_BANDS,
            },
            false,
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

    /// Tones, steady noise, bursts of noise of differing lengths and a
    /// rising noise, so that frames have one, two and four envelopes.
    fn signal(len: usize, seed: u32, shift: usize) -> Vec<f64> {
        let white = noise(len, seed);
        (0..len)
            .map(|t| {
                let burst = match ((t + shift) / 3000) % 5 {
                    1 => 0.3,
                    3 if (t + shift) % 3000 < 400 => 0.5,
                    4 => 0.4 * ((t + shift) % 3000) as f64 / 3000.0,
                    _ => 0.0,
                };
                0.2 * (TAU * 440.0 * t as f64 / 44_100.0).sin() + (0.02 + burst) * white[t]
            })
            .collect()
    }

    fn encode(channels: &[Vec<f64>], bits_per_second: u32) -> (Vec<Vec<u8>>, BandTables) {
        let config = StreamConfig {
            sampling_frequency: SamplingFrequency::Hz22050,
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
        };
        let mut encoder = SbrStreamEncoder::new(config, header()).unwrap();
        let bands = encoder.bands().clone();
        let mut frames = Vec::new();
        let mut sink = |frame: &[u8]| frames.push(frame.to_vec());
        let channels: Vec<&[f64]> = channels.iter().map(Vec::as_slice).collect();
        // In pieces of a length that divides no block.
        let len = channels[0].len();
        for start in (0..len).step_by(1001) {
            let piece: Vec<&[f64]> = channels
                .iter()
                .map(|c| &c[start..(start + 1001).min(len)])
                .collect();
            encoder.encode(&piece, &mut sink);
        }
        let end = encoder.finish(&mut sink);
        assert_eq!(end.frames as usize, frames.len());
        // The decoded output holds the input, DELAY samples late.
        assert!(2 * FRAME_SAMPLES * frames.len() >= len + DELAY);
        (frames, bands)
    }

    /// What a decoder holds of a channel from the frame before: its last
    /// envelope's values and resolution, and its last noise floor's.
    #[derive(Default, Clone)]
    struct Held {
        envelope: Option<(Vec<i32>, bool)>,
        noise: Option<Vec<i32>>,
    }

    /// Every frame's element is followed by a fill element of its SBR
    /// payload, which fills its bytes, with a header every
    /// HEADER_INTERVAL frames; the values decoded from it, in time across
    /// frames too, are within the ranges of 4.6.18.3.6; and the core codes
    /// no line from kx's up.
    #[test]
    fn every_frame_carries_a_valid_payload() {
        let len = 44_100 * 2;
        // A pair whose channels' bursts differ in time, in part of it.
        let shifted: Vec<f64> = (signal(len, 2, 0)
            .iter()
            .zip(signal(len, 2, 7000))
            .enumerate())
        .map(|(t, (a, b))| if t < len / 2 { *a } else { b })
        .collect();
        for channels in [vec![signal(len, 1, 0)], vec![signal(len, 1, 0), shifted]] {
            let pair = channels.len() == 2;
            let (frames, bands) = encode(&channels, if pair { 48_000 } else { 24_000 });
            let mut held = vec![Held::default(); channels.len()];
            let mut grids = std::collections::BTreeSet::new();
            // Whether frames were coded without coupling, and with it.
            let mut coupled = [false, false];
            let mut max_cnt = 0;
            for (n, frame) in frames.iter().enumerate() {
                let adts = adts_frame(frame);
                let block = raw_data_block(adts.raw_data_block, SamplingFrequency::Hz22050);
                // The SBR payload's fill element right after the element,
                // and any others fill data.
                let fill = &block.fills[0];
                assert_eq!(fill.after, 1, "frame {n}: the fill follows the element");
                for other in &block.fills[1..] {
                    assert!(other.payload.first().is_none_or(|b| b >> 4 == 0b0001));
                }
                max_cnt = max_cnt.max(fill.payload.len());
                // The core's lines from 32 kx up are zero in long windows.
                for ics in &block.elements[0].element.channels {
                    let info: &IcsInfo = &ics.info;
                    if info.transform() == Transform::Long {
                        let above: Vec<(usize, i32)> = ics.lines[0]
                            .iter()
                            .copied()
                            .enumerate()
                            .skip(32 * bands.kx())
                            .filter(|&(_, q)| q != 0)
                            .collect();
                        assert!(
                            above.is_empty(),
                            "frame {n}: {above:?} tns {:?} pulses {:?} len {}",
                            ics.tns.is_some(),
                            ics.pulses.is_some(),
                            ics.lines[0].len()
                        );
                    }
                }
                let (read, current, _) = extension_payload(
                    &fill.payload,
                    fill.payload.len(),
                    pair,
                    44_100,
                    Some(&header()),
                );
                assert_eq!(
                    read.header.is_some(),
                    n as u64 % HEADER_INTERVAL == 0,
                    "frame {n}"
                );
                assert_eq!(current, header());
                if read.header.is_some() {
                    held = vec![Held::default(); channels.len()];
                }
                let (grids_of, data, balance): (Vec<_>, Vec<_>, [bool; 2]) = match &read.data {
                    ElementData::Single(g, c) => (vec![g.clone()], vec![c.clone()], [false; 2]),
                    ElementData::Coupled(g, [c0, c1]) => {
                        coupled[1] = true;
                        (
                            vec![g.clone(), g.clone()],
                            vec![c0.clone(), c1.clone()],
                            [false, true],
                        )
                    }
                    ElementData::Independent([g0, g1], [c0, c1]) => {
                        coupled[0] = true;
                        (
                            vec![g0.clone(), g1.clone()],
                            vec![c0.clone(), c1.clone()],
                            [false; 2],
                        )
                    }
                };
                for (ch, (grid, c)) in grids_of.iter().zip(&data).enumerate() {
                    grids.insert(grid.envelopes());
                    let delta = if balance[ch] { 2 } else { 1 };
                    let previous = (held[ch].envelope.clone())
                        .map(|(v, high)| time_reference(&v, high, grid.freq_res(0), &bands));
                    let env = values(&c.envelopes, &c.df_env, delta, previous, |p, l| {
                        time_reference(p, grid.freq_res(l - 1), grid.freq_res(l), &bands)
                    });
                    let noise = values(
                        &c.noise,
                        &c.df_noise,
                        delta,
                        held[ch].noise.clone(),
                        |p, _| p.to_vec(),
                    );
                    for e in env.iter().flatten() {
                        if balance[ch] {
                            assert!(e % 2 == 0 && (0..=48).contains(e), "frame {n}: {e}");
                        } else {
                            assert!((0..=127).contains(e), "frame {n}: {e}");
                        }
                    }
                    for q in noise.iter().flatten() {
                        if balance[ch] {
                            assert!(q % 2 == 0 && (0..=24).contains(q), "frame {n}: {q}");
                        } else {
                            assert!((0..=30).contains(q), "frame {n}: {q}");
                        }
                    }
                    let last = grid.envelopes() - 1;
                    held[ch].envelope = Some((env[last].clone(), grid.freq_res(last)));
                    held[ch].noise = noise.last().cloned();
                }
            }
            // Frames of one, two and four envelopes, and payloads long
            // enough for esc_count.
            assert_eq!(grids.into_iter().collect::<Vec<_>>(), [1, 2, 4]);
            if pair {
                assert!(max_cnt >= 15, "{max_cnt}");
                assert_eq!(coupled, [true, true], "independent and coupled frames");
            }
        }
    }
}

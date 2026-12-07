// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The encoder as the library offers it: PCM in, frames out, as the PCM
//! arrives.

use chelys_core::__private::sample;
use chelys_core::{NonFiniteSample, Sample};

use super::config::{Config, ConfigError};
use super::sbr::encoder::HEADER_INTERVAL;
use super::sbr::stream::{DELAY as SBR_DELAY, SbrStreamEncoder};
use super::stream::{FRAME_SAMPLES, FrameSink, StreamEncoder, StreamEnd};

/// Encodes PCM as AAC, in the [`Profile`](super::Profile) of its
/// configuration, as it arrives. For what it codes, see the [crate
/// documentation](crate).
///
/// Output lags input: a frame is coded once its samples, and any the
/// encoder looks ahead to, have arrived, and [`finish`](Self::finish)
/// codes the rest. The input is converted a frame at a time, so a call of
/// any length needs no more memory than a few frames. The stream does not
/// depend on how the input is divided between calls. The decoded output
/// lags the input by [`delay`](Self::delay) samples, and ends with
/// [`Finished::padding`] samples past it, all of which are to be
/// discarded: they code silence, but decode only to near silence, as the
/// quantization of the input next to them spreads into them.
///
/// Each piece given to a [`FrameSink`] is one whole frame, which may be
/// taken on its own: an `adts_frame()` or a `raw_data_block()`, as
/// [`Config::framing`] asks. A closure keeps them apart:
///
/// ```
/// # use chelys_aac::{Config, Encoder, Framing, Rate};
/// let config = Config::new(48_000, 1, Rate::Constant { bits_per_second: 64_000 })
///     .framing(Framing::Raw);
/// let mut encoder = Encoder::new(config).unwrap();
/// let mut frames = Vec::new();
/// let mut out = |frame: &[u8]| frames.push(frame.to_vec());
/// encoder.encode_interleaved(&[0i16; 4096], &mut out).unwrap();
/// encoder.finish(&mut out);
/// assert_eq!(frames.len(), 5);
/// ```
pub struct Encoder {
    stream: Stream,
    /// Each channel's samples of the part of a call being converted.
    pcm: Vec<Vec<f64>>,
}

/// What codes the stream.
// An encoder holds one, made once: its size does not matter.
#[allow(clippy::large_enum_variant)]
enum Stream {
    Lc(StreamEncoder),
    /// AAC-LC at half the sample rate with SBR, and parametric stereo
    /// where configured.
    Sbr(SbrStreamEncoder),
}

/// What [`Encoder::finish`] gives.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Finished {
    /// The frames of the stream.
    pub frames: u64,
    /// The samples each channel was given.
    pub samples: u64,
    /// The samples that the decoded output of each channel ends with after
    /// the [delay](Encoder::delay) and the input, to be discarded as those
    /// of the delay are: they code the silence that pads the input, which
    /// decodes to near silence only. The frames' samples,
    /// [`samples_per_frame`](Encoder::samples_per_frame) times `frames`,
    /// are all three together.
    ///
    /// In AAC-LC, less than a frame. Under HE-AAC and HE-AAC v2, at least
    /// 962 and less than 962 and a frame: 962 samples are those by which a
    /// decoder's SBR delays its output, and a decoder that takes that delay
    /// out of its output needs them to give all of the input.
    pub padding: u64,
    /// The bytes of data streams that the last frames had no room for,
    /// dropped.
    pub data_stream_dropped: usize,
}

impl Encoder {
    /// # Errors
    ///
    /// If the configuration asks for a stream the encoder cannot write, as
    /// [`ConfigError`] lists.
    pub fn new(config: Config) -> Result<Self, ConfigError> {
        let lowered = config.lower()?;
        let stream = match lowered.sbr {
            None => {
                let mut stream = StreamEncoder::new(lowered.stream);
                if config.data_stream_bytes() > 0 {
                    stream = stream.with_data_stream(config.data_stream_bytes());
                }
                Stream::Lc(stream)
            }
            Some((header, ps)) => {
                let mut stream = match ps {
                    None => SbrStreamEncoder::new(lowered.stream, header),
                    Some((ps, envelopes)) => SbrStreamEncoder::new_parametric_stereo(
                        lowered.stream,
                        header,
                        ps,
                        envelopes,
                    ),
                }
                .expect("a configuration checked");
                if let Some(samples) = config.independent_period() {
                    stream = stream.with_independent_frames(samples);
                }
                Stream::Sbr(stream)
            }
        };
        Ok(Self {
            stream,
            pcm: vec![Vec::with_capacity(FRAME_SAMPLES); config.channels()],
        })
    }

    /// The number of channels the input has.
    pub fn channels(&self) -> usize {
        self.pcm.len()
    }

    /// The samples of each channel a frame codes: 1024, or 2048 under
    /// HE-AAC and HE-AAC v2, whose frames code AAC-LC's 1024 at half the
    /// sample rate.
    pub fn samples_per_frame(&self) -> usize {
        match &self.stream {
            Stream::Lc(_) => FRAME_SAMPLES,
            Stream::Sbr(_) => 2 * FRAME_SAMPLES,
        }
    }

    /// The samples, at the sample rate, by which a decoder's output lags the
    /// encoder's input: [`DELAY`](super::DELAY), 1024, in AAC-LC, and 3587
    /// under HE-AAC and HE-AAC v2, which adds to AAC-LC's frame, at half the
    /// sample rate, the delays of the filter banks that split the input
    /// between AAC-LC and SBR and of the decoder's SBR. The stream ends at
    /// least this far past the input, so that the decoded output holds all
    /// of it.
    ///
    /// The first frames code the silence before the input: the decoded
    /// output is this many samples, of near silence only and to be
    /// discarded, then the input, then [`Finished::padding`]. Nothing in a
    /// stream in ADTS or of raw frames tells a decoder to trim any of them.
    pub fn delay(&self) -> usize {
        match &self.stream {
            Stream::Lc(_) => super::DELAY,
            Stream::Sbr(_) => SBR_DELAY,
        }
    }

    /// The frames that a decoder decodes before a frame for the frame to
    /// decode correctly, as when it starts from the frame, or seeks to it:
    /// 1 in AAC-LC, the frame before, whose window the frame's overlaps;
    /// under HE-AAC and HE-AAC v2, 11, as no more than 10 frames apart
    /// carry the header of SBR, and of parametric stereo, without which a
    /// decoder decodes AAC-LC alone, and the frame before the one with the
    /// header is decoded too; and 2 where every frame carries the headers,
    /// as [`Config::independent_frames_every`] has them with a period of at
    /// most 2048 samples.
    ///
    /// The frames that [`Config::independent_frames_every`] chooses carry
    /// the headers themselves. A decoder that starts at one decodes SBR,
    /// and parametric stereo, from its start, but as its filter banks start
    /// empty, its output was measured to differ from the whole stream's, in
    /// the level of its bands or in its stereo image, for its first 2560
    /// samples or so under HE-AAC, and 3840 under HE-AAC v2. A decoder that
    /// starts at the frame before one, which carries no headers, gives the
    /// frame's output unlike the whole stream's for its first 512 samples
    /// or so under HE-AAC, and for its first 2048 under HE-AAC v2. Where
    /// every frame carries the headers, a decoder that starts at the frame
    /// before gives the frame's output unlike the whole stream's for its
    /// first 768 samples or so under HE-AAC, and 1536 under HE-AAC v2, and
    /// one that starts at the frame before that gives it like the whole
    /// stream's.
    ///
    /// Under HE-AAC v2, a decoder that starts at any frame without the
    /// headers may take the stream for mono, and then, in ADTS, refuse the
    /// frames from the next with the headers, or, in an MP4 file, give the
    /// later frames' two channels interleaved in an output it gives as one.
    /// A stream that such a decoder is to start anywhere carries the
    /// headers in every frame, with
    /// `independent_frames_every(NonZeroU32::new(2048))`, which takes about
    /// 1.2 kbit/s of the rate from AAC-LC at 44.1 kHz, and less at the
    /// lowest rates, and so gives about the quality of a stream that much
    /// lower in rate, and whose pre-roll is 2.
    ///
    /// [`Config::independent_frames_every`]: super::Config::independent_frames_every
    //
    // Measured on 9 tracks of the tuning set, of HE-AAC v2 at 44.1 kHz at
    // constant rates: the headers in every frame took 54 to 59 bits a frame
    // more of SBR at 16 to 48 kbit/s (1.16 to 1.26 kbit/s), 38 at 8 kbit/s
    // (0.82) and 35 at the lowest rate, 4996 bit/s (0.75). Graded with PEAQ
    // on the 51 tracks of the tuning set at 44.1 kHz and constant rates,
    // they cost 0.047 to 0.066 ODG on average under HE-AAC v2 at 24 and 32
    // kbit/s and HE-AAC in stereo at 32 and 48 and in mono at 24, every
    // track graded lower, through the noise measures and not bandwidth;
    // the default at 1.2 kbit/s less graded within 0.002 to 0.011 of that
    // in stereo and 0.033 lower in mono.
    //
    // Spec reading: a decoder is to give two channels of HE-AAC v2 wherever
    // it starts. With implicit signalling, as a stream in ADTS, which
    // carries no AudioSpecificConfig(), is taken to be, "the HE AAC v2
    // Profile decoder shall assume that PS data is available and decide the
    // number of output channels to be two for a single channel element
    // containing SBR data" (ISO/IEC 14496-3, 1.6.6.3; Table 1.33, note a);
    // with explicit signalling, as an MP4 file's AudioSpecificConfig()
    // gives it, the "Number of output channels is two for a single channel
    // element containing AAC+SBR+PS data" (Table 1.33, note c; 1.6.6.4).
    // Until the first ps_data() with a PS header, "A conformant decoder that
    // receives PS data shall output the mono signal in the two output
    // channels" (8.6.6.2), read as applying to the parametric stereo of
    // Annex 8.A, whose ps_data() it names. How often the headers are sent
    // is the encoder's to choose: "typically sent twice per second", and
    // "can any time be inserted" (4.5.2.8.2.1). So the stream keeps them
    // every 10 frames by default, and the pre-roll stays 11, at no cost to
    // a decoder that follows these clauses.
    //
    // Spec gap: ISO/IEC 14496-3 gives no count of the frames that a decoder
    // of SBR, and of parametric stereo, decodes before a frame for the
    // frame's output to be the whole stream's, where the headers are in
    // every frame: the decoder's filter banks start empty wherever it
    // starts, and their delays, and the decoder's SBR and parametric
    // stereo, reach into the output of the frames before. The pre-roll is
    // then the count measured to be enough, 2, where 1 was not.
    //
    // Settled by decoding with ffmpeg and FAAD2 (black box), with the core
    // coded without perceptual noise substitution, so that it could be
    // compared too, in blocks of 256 samples: the low band by its
    // difference, the high band by its energy, and the image by the share
    // of the side signal. From a frame chosen, the output was unlike for
    // 2560 samples under HE-AAC, in mono and stereo, in both, and under
    // HE-AAC v2 for 3328 in ffmpeg and 3840 in FAAD2. From the frame
    // before, the frame's was unlike for 512 under HE-AAC, in both, and
    // for 2048 under HE-AAC v2 in ffmpeg; FAAD2 decoded that segment of
    // HE-AAC v2 in ADTS as mono, and stopped at the frame chosen with
    // "Invalid number of channels". The conformance test is
    // `segments_differ_from_the_whole_stream_at_their_start_only` in
    // `chelys-conformance`'s `aac_segments`.
    //
    // Settled by decoding with ffmpeg and FAAD2 (black box): of HE-AAC v2
    // started at frames without the headers, ffmpeg gave two channels, the
    // same until the next frame with the headers, then a stereo image, in
    // ADTS and in an MP4 file of `chelys-mp4`'s. FAAD2 gave one channel:
    // in ADTS, up to the next frame with the headers, from which it
    // refused every frame with "Invalid number of channels"; in the MP4
    // file, logging nothing, the frames up to it, then the later frames'
    // two channels interleaved, in a WAV file of one channel. With the
    // headers in every frame, both gave two channels with nothing logged
    // from every start, in both. The conformance test is
    // `hev2_from_frames_without_the_headers` in `chelys-conformance`'s
    // `aac_segments`.
    //
    // Settled by decoding with ffmpeg and FAAD2 (black box), with the
    // headers in every frame and the core coded without perceptual noise
    // substitution, of HE-AAC in mono and stereo and of HE-AAC v2, at a
    // constant and a mean rate, in ADTS and in an MP4 file of
    // `chelys-mp4`'s, compared as above over the 10 frames from a frame:
    // started at the frame before, the frame's output was unlike for 512 to
    // 768 samples under HE-AAC, and 512 to 1536 under HE-AAC v2, and at the
    // frame two before, for none, in both, in both containers. FAAD2 leaves
    // out the output of the first frame of a file without an edit list,
    // which the comparison allows for. The conformance test is
    // `two_frames_before_suffice_where_every_frame_carries_the_headers` in
    // `chelys-conformance`'s `aac_segments`.
    pub fn pre_roll(&self) -> usize {
        match &self.stream {
            Stream::Lc(_) => 1,
            Stream::Sbr(stream) if stream.every_frame_carries_the_headers() => 2,
            Stream::Sbr(_) => HEADER_INTERVAL as usize + 1,
        }
    }

    /// The `AudioSpecificConfig()` of ISO/IEC 14496-3 that describes the
    /// stream to a decoder of its raw frames, as an MPEG-4 file carries it.
    /// Under HE-AAC and HE-AAC v2, it names SBR, or SBR and parametric
    /// stereo, as the stream's audio object type, with AAC-LC beneath it,
    /// and gives the sample rate of the decoded output with that of AAC-LC
    /// (clause 1.6.5.2, signalling 2.A).
    pub fn audio_specific_config(&self) -> Vec<u8> {
        match &self.stream {
            Stream::Lc(stream) => stream.audio_specific_config(),
            Stream::Sbr(stream) => stream.audio_specific_config(),
        }
    }

    /// The sample rate in Hz, of the input and of the decoded output.
    pub fn sample_rate(&self) -> u32 {
        match &self.stream {
            Stream::Lc(stream) => stream.sample_rate(),
            Stream::Sbr(stream) => stream.sample_rate(),
        }
    }

    /// The bytes of the decoder's input buffer (clause 8.2.3.1): 768, 6144
    /// bits, for each channel but the low frequency enhancement channel,
    /// within which the bit reservoir keeps the stream (clause 8.2.3.2):
    /// under HE-AAC and HE-AAC v2, for each channel of the AAC-LC they
    /// code, one under HE-AAC v2.
    pub fn decoder_buffer_bytes(&self) -> u32 {
        let bits = match &self.stream {
            Stream::Lc(stream) => stream.decoder_buffer_bits(),
            Stream::Sbr(stream) => stream.decoder_buffer_bits(),
        };
        bits / 8
    }

    /// Encodes interleaved samples, one of each channel in turn, and gives
    /// `out` the frames they complete. Samples beyond 65536 times full
    /// scale are clamped there.
    ///
    /// # Errors
    ///
    /// If a sample is NaN or infinite, [`NonFiniteSample`] names the first
    /// to be played, and none of the call is taken: `out` is given nothing,
    /// and the encoder is as it was before the call, with none of the
    /// samples taken and the bytes queued for data streams still queued.
    /// The samples may then be given again once made finite, or left out,
    /// or the stream finished. `i16` samples are never refused.
    ///
    /// # Panics
    ///
    /// If the number of samples is not a multiple of the number of
    /// channels.
    pub fn encode_interleaved<S: Sample, O: FrameSink + ?Sized>(
        &mut self,
        samples: &[S],
        out: &mut O,
    ) -> Result<(), NonFiniteSample> {
        let channels = self.channels();
        assert!(
            samples.len() % channels == 0,
            "{} samples are not a whole number of {channels}-channel frames",
            samples.len(),
        );
        // The whole call is checked before any of it is coded: the frames
        // given to `out` cannot be taken back.
        sample::check_interleaved(samples, channels)?;
        for part in samples.chunks(FRAME_SAMPLES * channels) {
            for (c, pcm) in self.pcm.iter_mut().enumerate() {
                pcm.clear();
                pcm.extend(
                    part.iter()
                        .skip(c)
                        .step_by(channels)
                        .map(|&s| sample::convert(s)),
                );
            }
            self.encode_converted(out);
        }
        Ok(())
    }

    /// Encodes one slice of samples per channel, and gives `out` the frames
    /// they complete. Samples beyond 65536 times full scale are clamped
    /// there.
    ///
    /// # Errors
    ///
    /// As [`encode_interleaved`](Self::encode_interleaved): if a sample is
    /// NaN or infinite, none of the call is taken.
    ///
    /// # Panics
    ///
    /// If the number of slices is not the number of channels, or the
    /// slices are of different lengths.
    pub fn encode_planar<S: Sample, O: FrameSink + ?Sized>(
        &mut self,
        channels: &[&[S]],
        out: &mut O,
    ) -> Result<(), NonFiniteSample> {
        assert_eq!(
            channels.len(),
            self.channels(),
            "one slice of samples per channel"
        );
        let len = channels[0].len();
        assert!(
            channels.iter().all(|c| c.len() == len),
            "every channel has the same number of samples"
        );
        // Checked whole first, as in `encode_interleaved`.
        sample::check_planar(channels)?;
        for start in (0..len).step_by(FRAME_SAMPLES) {
            let end = len.min(start + FRAME_SAMPLES);
            for (pcm, samples) in self.pcm.iter_mut().zip(channels) {
                pcm.clear();
                pcm.extend(samples[start..end].iter().map(|&s| sample::convert(s)));
            }
            self.encode_converted(out);
        }
        Ok(())
    }

    fn encode_converted<O: FrameSink + ?Sized>(&mut self, out: &mut O) {
        let channels: Vec<&[f64]> = self.pcm.iter().map(Vec::as_slice).collect();
        match &mut self.stream {
            Stream::Lc(stream) => stream.encode(&channels, out),
            Stream::Sbr(stream) => stream.encode(&channels, out),
        }
    }

    /// Queues `bytes` for the data streams of the frames coded from now on,
    /// as many a frame as [`Config::data_stream_bytes_per_frame`] allows.
    ///
    /// [`Config::data_stream_bytes_per_frame`]: super::Config::data_stream_bytes_per_frame
    pub fn push_data_stream(&mut self, bytes: &[u8]) {
        match &mut self.stream {
            Stream::Lc(stream) => stream.push_data_stream(bytes),
            Stream::Sbr(stream) => stream.push_data_stream(bytes),
        }
    }

    /// The bytes of data streams queued that no frame has carried yet.
    pub fn data_stream_pending(&self) -> usize {
        match &self.stream {
            Stream::Lc(stream) => stream.data_stream_pending(),
            Stream::Sbr(stream) => stream.data_stream_pending(),
        }
    }

    /// Ends the stream: pads the input with silence to whole frames, at
    /// least [`delay`](Self::delay) samples past it, so that the decoded
    /// output holds all of the input, and gives `out` the frames left.
    /// Under HE-AAC and HE-AAC v2, the decoded output holds at least 962
    /// samples more past the input (see [`Finished::padding`]).
    pub fn finish<O: FrameSink + ?Sized>(self, out: &mut O) -> Finished {
        let samples_per_frame = self.samples_per_frame() as u64;
        let delay = self.delay() as u64;
        let end: StreamEnd = match self.stream {
            Stream::Lc(stream) => stream.finish(out),
            Stream::Sbr(stream) => stream.finish(out),
        };
        Finished {
            frames: end.frames,
            samples: end.samples,
            padding: end.frames * samples_per_frame - delay - end.samples,
            data_stream_dropped: end.data_stream_dropped,
        }
    }
}

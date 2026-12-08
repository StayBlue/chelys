// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The MP4 file written as the stream is coded, its `MovieBox` last.

use std::fmt;
use std::io::{self, Seek, Write};

use chelys_aac::{Config, ConfigError, Finished, FrameSink, NonFiniteSample, Sample};

use super::{edit_delay, raw_encoder};
use crate::Unfinished;
use crate::aac::{BRANDS, Stream};
use crate::movie::Brands;
use crate::movie::streaming::StreamingFile;

/// Why a [`StreamingEncoder`] refused a call.
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamingEncodeError {
    /// A sample is NaN or infinite: none of the call is taken, and the
    /// encoder is as it was before the call.
    NonFiniteSample(NonFiniteSample),
    /// The output failed, now or before: the file cannot be finished.
    Io(io::Error),
}

impl From<NonFiniteSample> for StreamingEncodeError {
    fn from(e: NonFiniteSample) -> Self {
        Self::NonFiniteSample(e)
    }
}

impl From<io::Error> for StreamingEncodeError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl fmt::Display for StreamingEncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteSample(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for StreamingEncodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NonFiniteSample(e) => Some(e),
            Self::Io(e) => Some(e),
        }
    }
}

/// Encodes PCM as AAC, as [`chelys_aac::Encoder`] does, into an MP4 file,
/// written to its output as the frames are coded, so that the memory it
/// takes does not grow with the frames' bytes.
///
/// Its file presents what an [`Encoder`]'s of the same input does, its
/// frames the same, but its sample tables come last, after the frames, as
/// [`finish`](Self::finish) writes them, laid out as a
/// [`StreamingWriter`](crate::StreamingWriter)'s file is: in an `mdat` for
/// each second of frames, or in one `mdat` where the output is sought.
/// Until then, the encoder keeps 4 bytes for each frame, its size, and
/// little else but the bytes of data streams queued that no frame has
/// carried yet; `finish` builds the sample tables in memory before it
/// writes them, about as many bytes again. The file starts with the first
/// byte that the encoder writes, and the offsets of its sample tables
/// count from there, as a `StreamingWriter`'s do.
///
/// If the output fails, the encoder writes nothing more, and every later
/// call gives an error: what the output holds is not a file that plays,
/// and the frames are not kept to write it again elsewhere, as an
/// [`Encoder`]'s are.
///
/// ```
/// use std::io::Cursor;
///
/// use chelys_aac::{Config, Rate};
/// use chelys_mp4::aac::encode::StreamingEncoder;
///
/// let config = Config::new(44_100, 2, Rate::Constant { bits_per_second: 128_000 });
/// let mut encoder = StreamingEncoder::new_seekable(config, Cursor::new(Vec::new()))?;
/// encoder.encode_interleaved(&[0.0f32; 2 * 44_100])?;
/// let (finished, mp4) = encoder.finish()?;
/// assert_eq!(finished.samples, 44_100);
/// assert_eq!(&mp4.get_ref()[4..8], b"ftyp");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// [`Encoder`]: super::Encoder
pub struct StreamingEncoder<W> {
    encoder: chelys_aac::Encoder,
    stream: Stream,
    /// The samples the edit leaves out.
    delay: u32,
    /// Whether the stream is coded at a constant rate, which sets its
    /// `avgBitrate`.
    constant_rate: bool,
    file: StreamingFile<W>,
}

/// Gives each frame to the file as the encoder codes it, and keeps the
/// first error of the output.
struct Frames<'a, W> {
    file: &'a mut StreamingFile<W>,
    frame_samples: u32,
    error: Option<io::Error>,
}

impl<W: Write> FrameSink for Frames<'_, W> {
    fn frame(&mut self, frame: &[u8]) {
        if self.error.is_none() {
            self.error = self.file.push(frame, self.frame_samples).err();
        }
    }
}

impl<W: Write> StreamingEncoder<W> {
    /// An encoder of the stream `config` asks for, as [`Encoder::new`],
    /// into `out`, which need not be seekable, as a pipe, as for
    /// [`StreamingWriter::new`](crate::StreamingWriter::new).
    ///
    /// Nothing is written until the first frame is coded, or
    /// [`finish`](Self::finish).
    ///
    /// # Errors
    ///
    /// As [`Encoder::new`].
    ///
    /// [`Encoder::new`]: super::Encoder::new
    pub fn new(config: Config, out: W) -> Result<Self, ConfigError> {
        Self::with(config, out, StreamingFile::new)
    }

    /// An encoder of the stream `config` asks for, as [`Encoder::new`],
    /// into `out`, which is sought back to write the header of the one
    /// `mdat`, as for
    /// [`StreamingWriter::new_seekable`](crate::StreamingWriter::new_seekable):
    /// each frame is written as it is coded, and the encoder holds none.
    ///
    /// Nothing is written until the first frame is coded, or
    /// [`finish`](Self::finish).
    ///
    /// # Errors
    ///
    /// As [`Encoder::new`].
    ///
    /// [`Encoder::new`]: super::Encoder::new
    pub fn new_seekable(config: Config, out: W) -> Result<Self, ConfigError>
    where
        W: Seek,
    {
        Self::with(config, out, StreamingFile::new_seekable)
    }

    fn with(
        config: Config,
        out: W,
        file: impl FnOnce(Brands, u32, W) -> StreamingFile<W>,
    ) -> Result<Self, ConfigError> {
        let encoder = raw_encoder(config)?;
        let stream = Stream::of(&encoder);
        let delay = edit_delay(&encoder);
        Ok(Self {
            file: file(BRANDS, stream.sample_rate, out),
            encoder,
            stream,
            delay,
            constant_rate: config.rate().is_constant(),
        })
    }

    /// The number of channels the input has.
    pub fn channels(&self) -> usize {
        self.encoder.channels()
    }

    /// Runs `encode` on the encoder, giving the file the frames it codes.
    fn code(
        &mut self,
        encode: impl FnOnce(&mut chelys_aac::Encoder, &mut Frames<W>) -> Result<(), NonFiniteSample>,
    ) -> Result<(), StreamingEncodeError> {
        self.file.check()?;
        let mut frames = Frames {
            file: &mut self.file,
            frame_samples: self.stream.frame_samples,
            error: None,
        };
        encode(&mut self.encoder, &mut frames)?;
        match frames.error {
            Some(error) => Err(StreamingEncodeError::Io(error)),
            None => Ok(()),
        }
    }

    /// Encodes interleaved samples, as
    /// [`chelys_aac::Encoder::encode_interleaved`], and writes the frames
    /// they complete.
    ///
    /// # Errors
    ///
    /// [`StreamingEncodeError::NonFiniteSample`], as
    /// [`chelys_aac::Encoder::encode_interleaved`], if a sample is NaN or
    /// infinite: none of the call is taken, nothing is written, and the
    /// encoder is as it was before the call. [`StreamingEncodeError::Io`]
    /// if the output fails, or failed before.
    ///
    /// # Panics
    ///
    /// As [`chelys_aac::Encoder::encode_interleaved`].
    pub fn encode_interleaved<S: Sample>(
        &mut self,
        samples: &[S],
    ) -> Result<(), StreamingEncodeError> {
        self.code(|encoder, frames| encoder.encode_interleaved(samples, frames))
    }

    /// Encodes one slice of samples per channel, as
    /// [`chelys_aac::Encoder::encode_planar`], and writes the frames they
    /// complete.
    ///
    /// # Errors
    ///
    /// As [`encode_interleaved`](Self::encode_interleaved).
    ///
    /// # Panics
    ///
    /// As [`chelys_aac::Encoder::encode_planar`].
    pub fn encode_planar<S: Sample>(
        &mut self,
        channels: &[&[S]],
    ) -> Result<(), StreamingEncodeError> {
        self.code(|encoder, frames| encoder.encode_planar(channels, frames))
    }

    /// Queues `bytes` for the data streams of the frames coded from now on,
    /// as [`chelys_aac::Encoder::push_data_stream`]. Once the output has
    /// failed, no frame is coded, and `bytes` are dropped, not queued.
    pub fn push_data_stream(&mut self, bytes: &[u8]) {
        if self.file.check().is_ok() {
            self.encoder.push_data_stream(bytes);
        }
    }

    /// The bytes of data streams queued that no frame has carried yet.
    pub fn data_stream_pending(&self) -> usize {
        self.encoder.data_stream_pending()
    }

    /// The output.
    pub fn get_ref(&self) -> &W {
        self.file.get_ref()
    }

    /// The output, as it is: a file that plays only once
    /// [`finish`](Self::finish) has written it.
    pub fn into_inner(self) -> W {
        self.file.into_inner()
    }

    /// Ends the stream, as [`chelys_aac::Encoder::finish`], writes its last
    /// frames, then the file's `MovieBox`, and gives the output back, which
    /// it has flushed, with what the stream's end gave.
    ///
    /// # Errors
    ///
    /// [`Unfinished`], which gives the output back as it is, if it fails,
    /// or failed before, or does not write where it is sought, as a file
    /// opened for appending does: the file cannot be finished.
    pub fn finish(self) -> Result<(Finished, W), Unfinished<W, io::Error>> {
        let Self {
            encoder,
            stream,
            delay,
            constant_rate,
            mut file,
        } = self;
        if let Err(error) = file.check() {
            return Err(Unfinished::new(file.into_inner(), error));
        }
        let mut frames = Frames {
            file: &mut file,
            frame_samples: stream.frame_samples,
            error: None,
        };
        let finished = encoder.finish(&mut frames);
        if let Some(error) = frames.error {
            return Err(Unfinished::new(file.into_inner(), error));
        }
        let track = stream.track_of_frames(file.sizes(), constant_rate, delay);
        match file.finish(&track, finished.samples) {
            Ok(()) => Ok((finished, file.into_inner())),
            Err(error) => Err(Unfinished::new(file.into_inner(), error)),
        }
    }
}

#[cfg(test)]
mod tests {
    use chelys_aac::{Profile, Rate};

    use super::*;
    use crate::aac::encode::Encoder;
    use crate::boxes::read::{FourCcs, boxes};
    use crate::movie::streaming::tests::{movie_but_chunks, samples_of};

    fn tone(len: usize, phase: usize) -> Vec<f32> {
        (0..2 * len)
            .map(|i| ((phase + i / 2) as f32 * 0.03 + (i % 2) as f32).sin() * 0.3)
            .collect()
    }

    /// The files of `pcm` coded as `config` asks, of an [`Encoder`], and of
    /// a [`StreamingEncoder`] chunked and sought, given `pcm` in calls of
    /// `call` samples.
    fn files(config: Config, pcm: &[f32], call: usize) -> [Vec<u8>; 3] {
        let mut encoder = Encoder::new(config).unwrap();
        let mut chunked = StreamingEncoder::new(config, Vec::new()).unwrap();
        let mut sought =
            StreamingEncoder::new_seekable(config, io::Cursor::new(Vec::new())).unwrap();
        for samples in pcm.chunks(2 * call) {
            encoder.encode_interleaved(samples).unwrap();
            chunked.encode_interleaved(samples).unwrap();
            sought.encode_interleaved(samples).unwrap();
        }
        let mut whole = Vec::new();
        let finished = encoder.finish(&mut whole).unwrap();
        let (chunked_finished, chunked) = chunked.finish().unwrap();
        let (sought_finished, sought) = sought.finish().unwrap();
        assert_eq!(chunked_finished, finished);
        assert_eq!(sought_finished, finished);
        [whole, chunked, sought.into_inner()]
    }

    #[test]
    fn the_files_hold_the_frames_and_movie_of_the_file_written_whole() {
        let lc = Config::new(
            44_100,
            2,
            Rate::Constant {
                bits_per_second: 128_000,
            },
        );
        let vbr = Config::new(
            48_000,
            2,
            Rate::Variable {
                noise_offset_db: 0.0,
            },
        );
        let he = lc.profile(Profile::He);
        let v2 = lc.profile(Profile::HeV2);
        // The frames' duration in the track's timescale.
        let cases = [
            ("LC", lc, 1024, 44_100),
            ("VBR", vbr, 1024, 48_000),
            ("HE", he, 2048, 44_100),
            ("HE v2", v2, 2048, 44_100),
        ];
        for (name, config, frame_samples, timescale) in cases {
            for len in [0, 1, 5000, 3 * 44_100 + 17] {
                let pcm = tone(len, 0);
                let [whole, chunked, sought] = files(config, &pcm, 4321);
                let frames = samples_of(&whole);
                let movie = movie_but_chunks(&whole);
                for (layout, file) in [("chunked", &chunked), ("sought", &sought)] {
                    let context = format!("{name}, {len}, {layout}");
                    assert!(samples_of(file) == frames, "{context}");
                    assert!(movie_but_chunks(file) == movie, "{context}");
                    assert_eq!(boxes(file, 0).kinds().last().unwrap(), "moov");
                }
                let mdats = (boxes(&chunked, 0).iter())
                    .filter(|b| &b.kind == b"mdat")
                    .count();
                // An mdat for each second of frames.
                let per_chunk = (timescale as usize).div_ceil(frame_samples);
                assert_eq!(mdats, frames.len().div_ceil(per_chunk), "{name}, {len}");
            }
        }
    }

    /// A call refused for a sample that is not finite writes nothing, and
    /// leaves the file as if it had not been made.
    #[test]
    fn a_refused_call_leaves_the_file_unchanged() {
        let config = Config::new(
            48_000,
            2,
            Rate::Constant {
                bits_per_second: 128_000,
            },
        );
        let (a, b) = (tone(30_000, 0), tone(20_000, 30_000));
        let mut refused = tone(3000, 7000);
        refused[2 * 2500 + 1] = f32::NAN;
        let file = |refuse: bool| {
            let mut encoder = StreamingEncoder::new(config, Vec::new()).unwrap();
            encoder.encode_interleaved(&a).unwrap();
            let written = encoder.get_ref().len();
            if refuse {
                let error = encoder.encode_interleaved(&refused).unwrap_err();
                let StreamingEncodeError::NonFiniteSample(error) = error else {
                    panic!("{error}");
                };
                assert_eq!((error.channel, error.sample), (1, 2500));
                assert_eq!(encoder.get_ref().len(), written);
            }
            encoder.encode_interleaved(&b).unwrap();
            encoder.finish().unwrap().1
        };
        assert!(file(true) == file(false));
    }

    #[derive(Debug)]
    struct Failing {
        left: usize,
        after_failing: usize,
    }

    impl Write for Failing {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.left == 0 {
                self.after_failing += 1;
                return Err(io::Error::other("full"));
            }
            let n = bytes.len().min(self.left);
            self.left -= n;
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Once the output fails, the call fails, every later call too, and
    /// nothing more is given to the output, which `finish` gives back.
    #[test]
    fn a_failed_output_fails_every_later_call() {
        let config = Config::new(
            44_100,
            2,
            Rate::Constant {
                bits_per_second: 128_000,
            },
        );
        for left in [0, 10, 30_000, 70_000] {
            let out = Failing {
                left,
                after_failing: 0,
            };
            let mut encoder = StreamingEncoder::new(config, out).unwrap();
            let mut failed = false;
            for i in 0..10 {
                match encoder.encode_interleaved(&tone(44_100, i * 44_100)) {
                    Ok(()) => assert!(!failed, "{left}"),
                    Err(StreamingEncodeError::Io(error)) => {
                        failed = true;
                        assert_eq!(encoder.get_ref().after_failing, 1, "{left}: {error}");
                    }
                    Err(error) => panic!("{error}"),
                }
            }
            assert!(failed, "{left}");
            let pending = encoder.data_stream_pending();
            encoder.push_data_stream(&[0x5a; 4096]);
            assert_eq!(encoder.data_stream_pending(), pending, "{left}");
            let refused = encoder.finish().unwrap_err();
            assert_eq!(refused.to_string(), "the output failed earlier");
            assert_eq!(refused.into_writer().after_failing, 1, "{left}");
        }
        // Failing as the stream ends.
        let out = Failing {
            left: 200,
            after_failing: 0,
        };
        let encoder = StreamingEncoder::new(config, out).unwrap();
        let refused = encoder.finish().unwrap_err();
        assert_eq!(refused.to_string(), "full");
        assert_eq!(refused.into_writer().after_failing, 1);
    }
}

// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The MP4 file of packets, written as the packets come, its `MovieBox`
//! last.

use std::fmt;
use std::io::{self, Seek, Write};

use super::{FinishError, PacketError, Track};
use crate::Unfinished;
use crate::movie::streaming::StreamingFile;

/// Writes packets of FLAC, Opus, AAC-LC or ALAC, which any encoder made, as
/// an MP4 file, written to its output as the packets come, so that the
/// memory it takes does not grow with the packets' bytes.
///
/// It takes the packets as a [`Writer`](super::Writer) does, and its file
/// presents what a `Writer`'s of the same packets and length does, but its
/// sample tables come last, after the packets, as [`finish`](Self::finish)
/// writes them: a reader seeks to them before it plays the file, which a
/// player reading the file as it arrives, as from a network, cannot do
/// until it has the whole file. Until then, the writer keeps 4 bytes for
/// each packet, its size, and little else; `finish` builds the sample
/// tables in memory before it writes them, about as many bytes again.
///
/// The file is written as [`new`](Self::new) or
/// [`new_seekable`](Self::new_seekable) asks:
///
/// ```text
/// new                               new_seekable
///
/// ftyp                              ftyp
/// mdat   a second of packets        free   8 bytes, or none where the
/// mdat   the next second                   packets reach 4 GiB
/// ...                               mdat   every packet
/// moov   as a Writer's, but its     moov   as a Writer's
///        stsc and stco give each
///        mdat's packets
/// ```
///
/// The file starts with the first byte that the writer writes, at the
/// first packet, or at `finish` if there is none, and the offsets of its
/// sample tables count from there, as a `Writer`'s do from its file's
/// start: the file plays as a file of its own, from there, and not after
/// other bytes before it in the same output, such as those of a file it
/// is appended to. Each byte is written once, but for the
/// header of the seekable file's `mdat`. If the output fails, the writer
/// writes nothing more, and every later call gives an error: what the
/// output holds is not a file that plays, and the packets taken are not
/// kept to write it again elsewhere, as a `Writer` keeps them.
///
/// ```
/// use std::io::Cursor;
///
/// use chelys_mp4::{StreamingWriter, opus};
///
/// // Mono, of a pre-skip of 312 samples, and two packets of 20 ms of
/// // CELT, 960 samples each, as an encoder would give them.
/// let config = opus::Config::new(1, 312)?;
/// let mut writer = StreamingWriter::new_seekable(config, Cursor::new(Vec::new()));
/// writer.push(&[0xf8, 0xff, 0xfe])?;
/// writer.push(&[0xf8, 0xff, 0xfe])?;
/// let mp4 = writer.finish(Some(1000))?.into_inner();
/// assert_eq!(&mp4[4..12], b"ftypOpus");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct StreamingWriter<W> {
    track: Track,
    file: StreamingFile<W>,
    /// The duration of the last packet taken.
    last: Option<u32>,
    /// The samples that the packets decode to.
    samples: u64,
}

/// Why a [`StreamingWriter`] refused a packet.
#[derive(Debug)]
#[non_exhaustive]
pub enum StreamingPushError {
    /// The packet is not one of the codec, as far as the writer reads it
    /// (see [`PacketError`]). It is not taken, and nothing is written.
    Packet(PacketError),
    /// The output failed, now or before: the file cannot be finished.
    Io(io::Error),
}

impl fmt::Display for StreamingPushError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Packet(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for StreamingPushError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Packet(e) => Some(e),
            Self::Io(e) => Some(e),
        }
    }
}

impl From<PacketError> for StreamingPushError {
    fn from(e: PacketError) -> Self {
        Self::Packet(e)
    }
}

impl From<io::Error> for StreamingPushError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl<W: Write> StreamingWriter<W> {
    /// A writer of the stream `track` describes, as for [`Writer::new`],
    /// into `out`, which need not be seekable, as a pipe: the packets are
    /// gathered into chunks of about a second, at most 1 MiB, each written
    /// in an `mdat` of its own, which the writer holds until it is written.
    /// A packet larger than 1 MiB is written alone, as it is given.
    ///
    /// Nothing is written until the first packet, or [`finish`](Self::finish).
    ///
    /// [`Writer::new`]: super::Writer::new
    pub fn new(track: impl Into<Track>, out: W) -> Self {
        let track = track.into();
        let audio = track.audio_track(None);
        let file = StreamingFile::new(audio.brands, audio.timescale, out);
        Self::with(track, file)
    }

    /// A writer of the stream `track` describes, as for [`Writer::new`],
    /// into `out`, which is sought back to write the header of the one
    /// `mdat`, once the packets have ended: each packet is written as it
    /// is given, and the writer holds none. Many small packets are better
    /// written through a buffer, such as a [`BufWriter`](std::io::BufWriter).
    ///
    /// [`finish`](Self::finish) fails if `out` writes elsewhere than where
    /// it is sought, as a file opened for appending does.
    ///
    /// Nothing is written until the first packet, or [`finish`](Self::finish).
    ///
    /// [`Writer::new`]: super::Writer::new
    pub fn new_seekable(track: impl Into<Track>, out: W) -> Self
    where
        W: Seek,
    {
        let track = track.into();
        let audio = track.audio_track(None);
        let file = StreamingFile::new_seekable(audio.brands, audio.timescale, out);
        Self::with(track, file)
    }

    fn with(track: Track, file: StreamingFile<W>) -> Self {
        Self {
            track,
            file,
            last: None,
            samples: 0,
        }
    }

    /// Takes the next packet, as [`Writer::push`](super::Writer::push)
    /// does, and writes it, or adds it to the chunk being gathered.
    ///
    /// # Errors
    ///
    /// [`StreamingPushError::Packet`] if the packet is not one of the
    /// codec: it is not taken. [`StreamingPushError::Io`] if the output
    /// fails, or failed before.
    ///
    /// # Panics
    ///
    /// If the packet reaches 4 GiB.
    pub fn push(&mut self, packet: &[u8]) -> Result<(), StreamingPushError> {
        self.take(packet, None)
    }

    /// Takes the next packet of `duration` samples, as
    /// [`Writer::push_with_duration`](super::Writer::push_with_duration)
    /// does, and writes it, or adds it to the chunk being gathered.
    ///
    /// # Errors
    ///
    /// As [`push`](Self::push), and [`StreamingPushError::Packet`] if
    /// `duration` is not one the packet can have.
    ///
    /// # Panics
    ///
    /// If the packet reaches 4 GiB.
    pub fn push_with_duration(
        &mut self,
        packet: &[u8],
        duration: u32,
    ) -> Result<(), StreamingPushError> {
        self.take(packet, Some(duration))
    }

    fn take(&mut self, packet: &[u8], duration: Option<u32>) -> Result<(), StreamingPushError> {
        self.file.check()?;
        let duration = self.track.duration(packet, duration)?;
        self.file.push(packet, duration)?;
        self.samples += u64::from(duration);
        self.last = Some(duration);
        Ok(())
    }

    /// The samples of each channel that the packets taken decode to, any
    /// delay included, in the track's timescale, as
    /// [`Writer::samples`](super::Writer::samples).
    pub fn samples(&self) -> u64 {
        self.samples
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

    /// Writes the packets gathered, then the file's `MovieBox`, of `length`
    /// samples of each channel, as [`Writer::finish`] does, and gives the
    /// output back, which it has flushed.
    ///
    /// # Errors
    ///
    /// [`Unfinished`], which gives the writer back, if
    /// [`FinishError::End`]: the packets cannot end as asked, as for
    /// [`Writer::finish`]. Nothing is then written, and the writer can be
    /// given further packets, or finish with another length. Or if
    /// [`FinishError::Io`]: the output fails, or failed before, or does not
    /// write where it is sought; the file cannot be finished, and the writer
    /// given back only gives the output.
    ///
    /// [`Writer::finish`]: super::Writer::finish
    pub fn finish(mut self, length: Option<u64>) -> Result<W, Unfinished<Self, FinishError>> {
        if let Err(error) = self.file.check() {
            return Err(Unfinished::new(self, FinishError::Io(error)));
        }
        let sizes = self.file.sizes();
        let (audio, presented) =
            match self
                .track
                .presentation(length, self.samples, self.last, sizes)
            {
                Ok(presentation) => presentation,
                Err(error) => return Err(Unfinished::new(self, FinishError::End(error))),
            };
        match self.file.finish(&audio, presented) {
            Ok(()) => Ok(self.file.into_inner()),
            Err(error) => Err(Unfinished::new(self, FinishError::Io(error))),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::boxes::read::{FourCcs, boxes, find};
    use crate::flac::tests::streaminfo;
    use crate::movie::streaming::tests::{movie_but_chunks, samples_of};
    use crate::{EndError, Writer, aac, alac, flac, opus};

    /// The files of `packets`, each of its duration if given, of a
    /// [`Writer`], and of a [`StreamingWriter`] chunked and sought.
    fn files(
        track: impl Into<Track>,
        packets: &[(Vec<u8>, Option<u32>)],
        length: Option<u64>,
    ) -> [Vec<u8>; 3] {
        let track = track.into();
        let mut writer = Writer::new(track.clone());
        let mut chunked = StreamingWriter::new(track.clone(), Vec::new());
        let mut sought = StreamingWriter::new_seekable(track, io::Cursor::new(Vec::new()));
        for (packet, duration) in packets {
            match duration {
                Some(duration) => {
                    writer.push_with_duration(packet, *duration).unwrap();
                    chunked.push_with_duration(packet, *duration).unwrap();
                    sought.push_with_duration(packet, *duration).unwrap();
                }
                None => {
                    writer.push(packet).unwrap();
                    chunked.push(packet).unwrap();
                    sought.push(packet).unwrap();
                }
            }
        }
        assert_eq!(chunked.samples(), writer.samples());
        let mut whole = Vec::new();
        writer.finish(length, &mut whole).unwrap();
        let chunked = chunked.finish(length).unwrap();
        let sought = sought.finish(length).unwrap().into_inner();
        [whole, chunked, sought]
    }

    /// Each file holds the packets, and its `MovieBox` is the one a
    /// `Writer` writes, but for where the packets are.
    fn assert_alike(files: &[Vec<u8>; 3], packets: &[(Vec<u8>, Option<u32>)], context: &str) {
        let packets: Vec<Vec<u8>> = packets.iter().map(|(p, _)| p.clone()).collect();
        let [whole, chunked, sought] = files;
        assert_eq!(boxes(whole, 0).kinds(), ["ftyp", "moov", "mdat"]);
        let expected = movie_but_chunks(whole);
        for (name, file) in [("chunked", chunked), ("sought", sought)] {
            let ftyp = find(whole, &[b"ftyp"]);
            assert_eq!(
                file[..ftyp.payload.len() + 8],
                whole[..ftyp.payload.len() + 8]
            );
            assert_eq!(boxes(file, 0).kinds().last().unwrap(), "moov");
            assert!(samples_of(file) == packets, "{context}, {name}");
            assert!(movie_but_chunks(file) == expected, "{context}, {name}");
        }
    }

    fn opus_packet(size: usize) -> Vec<u8> {
        let mut packet = vec![0xa5; size];
        packet[0] = 31 << 3;
        packet
    }

    fn flac_frame(block_size: u16, size: usize) -> Vec<u8> {
        let mut frame = vec![0xff, 0xf8, 0x79, 0x18, 0x00];
        frame.extend_from_slice(&(block_size - 1).to_be_bytes());
        frame.resize(size, 0x5a);
        frame
    }

    #[test]
    fn the_files_of_every_codec_present_what_a_writer_s_do() {
        let opus: Vec<_> = (0..200).map(|i| (opus_packet(10 + i % 13), None)).collect();
        let config = opus::Config::new(2, 312).unwrap();
        for length in [None, Some(200 * 960 - 312 - 500)] {
            let made = files(config.clone(), &opus, length);
            assert_alike(&made, &opus, &format!("Opus, {length:?}"));
            let chunked = &made[1];
            let mdats = boxes(chunked, 0)
                .kinds()
                .iter()
                .filter(|k| *k == "mdat")
                .count();
            assert_eq!(mdats, 4, "50 packets of 20 ms to each");
        }

        let config = flac::Config::from_streaminfo(&streaminfo(1000, 1000, 44_100, 2, 16)).unwrap();
        let mut flac: Vec<_> = (0..100).map(|i| (flac_frame(1000, 40 + i), None)).collect();
        flac.push((flac_frame(321, 30), None));
        let made = files(config, &flac, Some(100 * 1000 + 321));
        assert_alike(&made, &flac, "FLAC");

        let config = aac::Config::from_audio_specific_config(&[0x12, 0x10], Some(1024)).unwrap();
        let aac: Vec<_> = (0..100).map(|i| (vec![0x21; 200 + i], None)).collect();
        let made = files(config, &aac, Some(99 * 1024 - 1024 + 1));
        assert_alike(&made, &aac, "AAC");

        let cookie = crate::alac::tests::cookie(4096, 16, 2, 44_100);
        let config = alac::Config::from_magic_cookie(&cookie).unwrap();
        let mut alac: Vec<_> = (0..30).map(|i| (vec![0x20; 3000 + i], None)).collect();
        alac.push((vec![0x20; 50], Some(942)));
        let made = files(config, &alac, None);
        assert_alike(&made, &alac, "ALAC");
    }

    #[test]
    fn no_packets_or_one_make_the_files_a_writer_s_do() {
        let config = opus::Config::new(1, 312).unwrap();
        let made = files(config.clone(), &[], None);
        assert_alike(&made, &[], "none");
        for file in &made[1..] {
            assert_eq!(boxes(file, 0).kinds(), ["ftyp", "moov"]);
        }
        let one = [(opus_packet(10), None)];
        let made = files(config, &one, Some(100));
        assert_alike(&made, &one, "one");
        assert_eq!(boxes(&made[1], 0).kinds(), ["ftyp", "mdat", "moov"]);
        assert_eq!(boxes(&made[2], 0).kinds(), ["ftyp", "free", "mdat", "moov"]);
    }

    /// A length refused gives the writer back, having written nothing
    /// more, to take further packets and finish.
    #[test]
    fn a_refused_length_gives_the_writer_back_to_finish_as_asked() {
        let packets: Vec<_> = (0..120).map(|i| (opus_packet(10 + i % 13), None)).collect();
        let length = 120 * 960 - 312 - 500;
        for seekable in [false, true] {
            let config = opus::Config::new(2, 312).unwrap();
            let expected = &files(config.clone(), &packets, Some(length))[1 + seekable as usize];
            let mut writer = if seekable {
                StreamingWriter::new_seekable(config, io::Cursor::new(Vec::new()))
            } else {
                StreamingWriter::new(config, io::Cursor::new(Vec::new()))
            };
            for (packet, _) in &packets[..100] {
                writer.push(packet).unwrap();
            }
            let written = writer.get_ref().get_ref().len();
            let refused = writer.finish(Some(length)).unwrap_err();
            let FinishError::End(EndError::Length(error)) = refused.error() else {
                panic!("{refused:?}");
            };
            assert_eq!(error.samples, 100 * 960 - 312);
            let mut writer = refused.into_writer();
            assert_eq!(writer.get_ref().get_ref().len(), written);
            for (packet, _) in &packets[100..] {
                writer.push(packet).unwrap();
            }
            let file = writer.finish(Some(length)).unwrap().into_inner();
            assert!(file == *expected, "{seekable}");
        }
    }

    /// An output that fails after `left` bytes, and counts the writes it
    /// is given after it fails.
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

    impl Seek for Failing {
        fn seek(&mut self, _: io::SeekFrom) -> io::Result<u64> {
            Ok(0)
        }
    }

    /// Once the output fails, every call fails, and nothing more is given
    /// to it; a packet refused before then does not.
    #[test]
    fn a_failed_output_fails_every_later_call() {
        for seekable in [false, true] {
            let out = Failing {
                left: 1000,
                after_failing: 0,
            };
            let config = opus::Config::new(1, 312).unwrap();
            let mut writer = if seekable {
                StreamingWriter::new_seekable(config, out)
            } else {
                StreamingWriter::new(config, out)
            };
            assert!(matches!(
                writer.push(&[]),
                Err(StreamingPushError::Packet(PacketError::OpusPacket))
            ));
            let mut failed = None;
            for i in 0..200 {
                match writer.push(&opus_packet(20)) {
                    Ok(()) => assert!(failed.is_none()),
                    Err(StreamingPushError::Io(e)) => {
                        failed.get_or_insert(i);
                        assert_eq!(writer.get_ref().after_failing, 1, "{e}");
                    }
                    Err(e) => panic!("{e}"),
                }
            }
            let failed = failed.unwrap();
            assert!(failed < 200, "{seekable}");
            assert_eq!(writer.samples(), 960 * failed);
            assert!(matches!(writer.push(&[]), Err(StreamingPushError::Io(_))));
            let refused = writer.finish(None).unwrap_err();
            assert!(matches!(refused.error(), FinishError::Io(_)));
            let writer = refused.into_writer();
            let refused = writer.finish(Some(0)).unwrap_err();
            assert!(matches!(refused.error(), FinishError::Io(_)));
            assert_eq!(refused.into_writer().into_inner().after_failing, 1);
        }
    }

    /// The output failing as the file ends gives the writer back, which
    /// fails again, and gives its output.
    #[test]
    fn a_failed_end_gives_the_output_back() {
        let out = Failing {
            left: 300,
            after_failing: 0,
        };
        let mut writer = StreamingWriter::new(opus::Config::new(1, 312).unwrap(), out);
        writer.push(&opus_packet(20)).unwrap();
        let refused = writer.finish(None).unwrap_err();
        assert!(matches!(refused.error(), FinishError::Io(_)));
        assert_eq!(refused.to_string(), "full");
        let refused = refused.into_writer().finish(None).unwrap_err();
        assert!(matches!(refused.error(), FinishError::Io(_)));
        assert_eq!(refused.into_writer().into_inner().after_failing, 1);
    }
}

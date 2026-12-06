// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The MP4 file of packets, written whole once the stream has ended.

use std::fmt;
use std::io::{self, Write};

use super::{EndError, PacketError, Track};
use crate::Unfinished;
use crate::movie::progressive::write_file;

/// Writes packets of FLAC, Opus, AAC-LC or ALAC, which any encoder made, as
/// an MP4 file, which [`finish`](Self::finish) writes whole.
///
/// Each packet is a sample of the track: a FLAC frame, an Opus packet, one
/// per stream for a stream of several, an AAC `raw_data_block()`, or an
/// ALAC packet. The packets are kept in memory
/// until the file is written, its sample tables before them, as they
/// describe each packet. A [`FragmentedWriter`](super::FragmentedWriter)
/// writes a file as the packets come instead.
///
/// ```
/// use chelys_mp4::{Writer, opus};
///
/// // Mono, of a pre-skip of 312 samples, and two packets of 20 ms of
/// // CELT, 960 samples each, as an encoder would give them.
/// let config = opus::Config::new(1, 312)?;
/// let mut writer = Writer::new(config);
/// writer.push(&[0xf8, 0xff, 0xfe])?;
/// writer.push(&[0xf8, 0xff, 0xfe])?;
/// let mut mp4 = Vec::new();
/// writer.finish(Some(1000), &mut mp4)?;
/// assert_eq!(&mp4[4..12], b"ftypOpus");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Writer {
    track: Track,
    data: Vec<u8>,
    sizes: Vec<u32>,
    durations: Vec<u32>,
    /// The samples that the packets decode to.
    samples: u64,
}

/// Why a [`Writer`] could not write its file.
#[derive(Debug)]
#[non_exhaustive]
pub enum FinishError {
    /// The stream cannot end as asked: the length given is not one the
    /// packets present, or they end before their delay. See
    /// [`Writer::finish`]. Nothing was written.
    End(EndError),
    /// The output failed.
    Io(io::Error),
}

impl fmt::Display for FinishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::End(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for FinishError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::End(e) => Some(e),
            Self::Io(e) => Some(e),
        }
    }
}

impl From<io::Error> for FinishError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl Writer {
    /// A writer of the stream `track` describes: a [`flac::Config`], an
    /// [`opus::Config`], an [`aac::Config`] or an [`alac::Config`].
    ///
    /// [`flac::Config`]: crate::flac::Config
    /// [`opus::Config`]: crate::opus::Config
    /// [`aac::Config`]: crate::aac::Config
    /// [`alac::Config`]: crate::alac::Config
    pub fn new(track: impl Into<Track>) -> Self {
        Self {
            track: track.into(),
            data: Vec::new(),
            sizes: Vec::new(),
            durations: Vec::new(),
            samples: 0,
        }
    }

    /// Takes the next packet, whose duration it reads from the packet: a
    /// FLAC frame's block size, or an Opus packet's frames. An AAC packet,
    /// a `raw_data_block()` whose ADTS header, if it had one, has been
    /// taken off, lasts a frame, as its configuration says, and an ALAC
    /// packet the cookie's frame length; one that lasts another, as the
    /// last packet of a stream often does, is given with its duration by
    /// [`push_with_duration`](Self::push_with_duration).
    ///
    /// # Errors
    ///
    /// [`PacketError`] if the packet is not one of the codec, as far as the
    /// writer reads it (see [`PacketError`]). It is not taken.
    ///
    /// # Panics
    ///
    /// If the packet reaches 4 GiB.
    pub fn push(&mut self, packet: &[u8]) -> Result<(), PacketError> {
        self.take(packet, None)
    }

    /// Takes the next packet as [`push`](Self::push) does, but of
    /// `duration` samples of each channel, in the track's timescale: for
    /// ALAC, the samples its header gives where it gives them, as for a
    /// stream's last packet, which the writer does not read; for the other
    /// codecs, the duration that `push` would read, which is checked.
    ///
    /// # Errors
    ///
    /// [`PacketError`] as for [`push`](Self::push), and
    /// [`PacketError::ZeroDuration`] if an ALAC packet's `duration` is 0,
    /// and [`PacketError::Duration`] if another codec's packet does not
    /// last `duration`. The packet is not taken.
    ///
    /// # Panics
    ///
    /// If the packet reaches 4 GiB.
    pub fn push_with_duration(&mut self, packet: &[u8], duration: u32) -> Result<(), PacketError> {
        self.take(packet, Some(duration))
    }

    fn take(&mut self, packet: &[u8], duration: Option<u32>) -> Result<(), PacketError> {
        let duration = self.track.duration(packet, duration)?;
        self.data.extend_from_slice(packet);
        self.sizes
            .push(u32::try_from(packet.len()).expect("a packet under 4 GiB"));
        self.durations.push(duration);
        self.samples += u64::from(duration);
        Ok(())
    }

    /// The samples of each channel that the packets taken decode to, any
    /// delay included, in the track's timescale: at the sample rate for
    /// FLAC, AAC and ALAC, and at 48 kHz for Opus.
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Writes the file to `out`, which need not be seekable, as the file is
    /// written from its start to its end. It presents `length` samples of
    /// each channel, in the track's timescale, if given, and otherwise every
    /// sample that the packets decode to.
    ///
    /// For Opus, and AAC whose delay is given, the samples presented follow
    /// the pre-skip or the delay, which the file's edit list leaves out, and
    /// `length` is that of the input, the samples before the padding that
    /// the stream ends with, where the edit ends. The edit is to end within
    /// the last packet; of AAC with SBR, it may also end before the last
    /// packet, by less than the samples by which a decoder's SBR delays its
    /// output, 962 or 481 (ISO/IEC 14496-3, Table 1.34), as a decoder that
    /// takes that delay out of its output needs the packets to decode them
    /// past the input's end. For FLAC and ALAC, which
    /// have neither, and AAC whose delay is not given, `length`, if given, is to
    /// be every sample the packets decode to, as a check of the stream: the
    /// file has no edit list.
    ///
    /// # Errors
    ///
    /// [`Unfinished`], which gives the writer back as it was, if
    /// [`FinishError::End`]: the packets end before their delay, or
    /// `length` is given and is more than the packets present, or would end
    /// the presentation before the last packet, and further before it than
    /// SBR allows, or without an edit list before the last packet's end;
    /// nothing is then written. Or if
    /// [`FinishError::Io`]: `out` failed, and may hold the start of the
    /// file, which is to be discarded; the writer can write the file again,
    /// as to another output.
    pub fn finish<W: Write + ?Sized>(
        self,
        length: Option<u64>,
        out: &mut W,
    ) -> Result<(), Unfinished<Self, FinishError>> {
        match self.write(length, out) {
            Ok(()) => Ok(()),
            Err(error) => Err(Unfinished::new(self, error)),
        }
    }

    /// Writes the file, as [`finish`](Self::finish) does, its checks before
    /// any byte.
    fn write<W: Write + ?Sized>(
        &self,
        length: Option<u64>,
        out: &mut W,
    ) -> Result<(), FinishError> {
        let track = &self.track;
        let last = self.durations.last().copied();
        let end = (track.end(length, self.samples, last)).map_err(FinishError::End)?;
        let mut audio = track.audio_track(Some(&self.sizes));
        let presented = match last {
            // Spec reading: the Opus mapping has the last sample last only
            // to the input's end, "the duration of the last Opus sample of an
            // Opus bitstream is given by multiplying the number of the valid
            // samples by the value produced by dividing the value of the
            // timescale field in the Media Header Box by 48000" (clause
            // 4.3.4); but its example keeps the last sample's whole duration,
            // 18 samples of 1920 and a media of 34560, and ends the
            // presentation with the edit alone, of `segment_duration` 33600
            // from `media_time` 312 (clause 4.7). The file written whole
            // follows the example, as AAC's does: its edit gives the end. The
            // last sample's duration is what clause 4.4 offers where the edit
            // cannot give the end, "in the case producing movie fragments on
            // the fly", which the fragmented file does (see
            // `FragmentedWriter::finish`).
            //
            // Settled by decoding with ffmpeg and GStreamer (`qtdemux`,
            // `opusdec`, `audiosegmentclip`; black box): both present
            // the files of the example's form from the pre-skip to the
            // input's end, to the sample, as ffmpeg presents the Ogg Opus
            // files the packets came in, though ffmpeg n9.1 presents
            // nothing of an input no longer than the pre-skip; ffmpeg
            // decodes them to exactly the samples of the Ogg Opus files,
            // and GStreamer, whose libopus decodes otherwise, to within
            // 2^-11 of them. The
            // conformance tests are
            // `ffmpeg_decodes_opus_in_mp4_files_as_the_ogg_opus_files` and
            // `gstreamer_decodes_opus_in_mp4_files_as_the_ogg_opus_files`.
            Some(_) => end - track.delay(),
            // Spec reading: a stream of no packets is a track of no samples,
            // which needs no edit to present nothing; the Opus mapping's
            // edit list, which "shall be present", leaves out priming
            // samples that such a track does not have.
            None => {
                audio.delay = None;
                0
            }
        };
        write_file(
            &audio,
            &self.sizes,
            &self.durations,
            presented,
            &self.data,
            out,
        )?;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::LengthError;
    use crate::boxes::read::{FourCcs, boxes, children, find, u32_at};
    use crate::flac::tests::streaminfo;
    use crate::{aac, alac, flac, opus};

    /// An Opus packet of one frame of 20 ms of CELT, of `size` bytes.
    fn opus_packet(size: usize) -> Vec<u8> {
        let mut packet = vec![0xa5; size];
        packet[0] = 31 << 3;
        packet
    }

    /// A FLAC frame of `block_size` samples, uncommon or not, of `size`
    /// bytes.
    fn flac_frame(block_size: u16, size: usize) -> Vec<u8> {
        let mut frame = vec![0xff, 0xf8, 0x79, 0x18, 0x00];
        frame.extend_from_slice(&(block_size - 1).to_be_bytes());
        frame.resize(size, 0x5a);
        frame
    }

    fn stbl(file: &[u8], kind: &[u8; 4]) -> Vec<u32> {
        let path = [b"moov", b"trak", b"mdia", b"minf", b"stbl", kind];
        let payload = find(file, &path).payload;
        (4..payload.len())
            .step_by(4)
            .map(|at| u32_at(payload, at))
            .collect()
    }

    #[test]
    fn an_opus_file_leaves_out_the_pre_skip_and_the_padding() {
        let mut writer = Writer::new(opus::Config::new(2, 312).unwrap());
        for size in [10, 20, 30] {
            writer.push(&opus_packet(size)).unwrap();
        }
        assert_eq!(writer.samples(), 2880);
        let mut file = Vec::new();
        writer.finish(Some(2000), &mut file).unwrap();
        assert_eq!(boxes(&file, 0).kinds(), ["ftyp", "moov", "mdat"]);
        assert_eq!(find(&file, &[b"ftyp"]).payload, b"Opus\0\0\0\0Opusiso2");
        let mdat = find(&file, &[b"mdat"]).payload;
        assert_eq!(
            mdat,
            [opus_packet(10), opus_packet(20), opus_packet(30)].concat()
        );
        // Every packet keeps its duration: the edit ends at the input's
        // end, 2312.
        assert_eq!(stbl(&file, b"stts"), [1, 3, 960]);
        let elst = find(&file, &[b"moov", b"trak", b"edts", b"elst"]);
        assert_eq!(
            &elst.payload[4..16],
            [[0, 0, 0, 1], 2000u32.to_be_bytes(), 312u32.to_be_bytes()].concat()
        );
        let mdhd = find(&file, &[b"moov", b"trak", b"mdia", b"mdhd"]);
        assert_eq!(u32_at(mdhd.payload, 12), 48_000);
        assert_eq!(u32_at(mdhd.payload, 16), 2880);
        let sgpd = find(
            &file,
            &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"sgpd"],
        );
        assert_eq!(
            sgpd.payload,
            [
                &[1, 0, 0, 0][..],
                b"roll",
                &[0, 0, 0, 2],
                &[0, 0, 0, 1],
                &[0xff, 0xfc]
            ]
            .concat()
        );
        let stbl_box = find(&file, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]);
        assert_eq!(
            children(&stbl_box).kinds(),
            ["stsd", "stts", "stsc", "stsz", "stco", "sbgp", "sgpd"]
        );
        // Without a length, every sample after the pre-skip.
        let mut writer = Writer::new(opus::Config::new(2, 312).unwrap());
        writer.push(&opus_packet(10)).unwrap();
        let mut file = Vec::new();
        writer.finish(None, &mut file).unwrap();
        assert_eq!(stbl(&file, b"stts"), [1, 1, 960]);
        let elst = find(&file, &[b"moov", b"trak", b"edts", b"elst"]);
        assert_eq!(u32_at(elst.payload, 8), 648);
    }

    #[test]
    fn a_flac_file_presents_every_frame() {
        let config = flac::Config::from_streaminfo(&streaminfo(1000, 1000, 44_100, 2, 16)).unwrap();
        let mut writer = Writer::new(config);
        let frames = [
            flac_frame(1000, 40),
            flac_frame(1000, 40),
            flac_frame(321, 30),
        ];
        for frame in &frames {
            writer.push(frame).unwrap();
        }
        let mut file = Vec::new();
        writer.finish(Some(2321), &mut file).unwrap();
        assert_eq!(find(&file, &[b"ftyp"]).payload, b"mp42\0\0\0\0mp42isom");
        assert_eq!(find(&file, &[b"mdat"]).payload, frames.concat());
        assert_eq!(
            children(&find(&file, &[b"moov", b"trak"])).kinds(),
            ["tkhd", "mdia"]
        );
        assert_eq!(stbl(&file, b"stts"), [2, 2, 1000, 1, 321]);
        let tkhd = find(&file, &[b"moov", b"trak", b"tkhd"]);
        assert_eq!(u32_at(tkhd.payload, 20), 2321);
        let stbl_box = find(&file, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]);
        assert_eq!(
            children(&stbl_box).kinds(),
            ["stsd", "stts", "stsc", "stsz", "stco"]
        );
    }

    #[test]
    fn a_length_the_packets_do_not_present_is_refused() {
        let config = flac::Config::from_streaminfo(&streaminfo(1000, 1000, 44_100, 2, 16)).unwrap();
        let mut writer = Writer::new(config);
        writer.push(&flac_frame(1000, 40)).unwrap();
        let mut file = Vec::new();
        let refused = writer.finish(Some(999), &mut file).unwrap_err();
        assert!(
            matches!(
                refused.error(),
                FinishError::End(EndError::Length(LengthError {
                    length: 999,
                    samples: 1000
                }))
            ),
            "{refused}"
        );
        assert!(file.is_empty());
        let mut writer = Writer::new(opus::Config::new(1, 312).unwrap());
        writer.push(&opus_packet(10)).unwrap();
        writer.push(&opus_packet(10)).unwrap();
        // Within the first packet, so that the second is past the end.
        let refused = writer.finish(Some(600), &mut file).unwrap_err();
        assert!(matches!(refused.error(), FinishError::End(_)), "{refused}");
        assert!(file.is_empty());
    }

    /// A writer refused a length, given back, writes the file of the
    /// length it is then given, byte for byte the file of a writer given
    /// that length first; and given further packets, the file of them all.
    #[test]
    fn a_refused_length_gives_the_writer_back_to_finish_as_asked() {
        let packets: Vec<Vec<u8>> = (0..60).map(|i| opus_packet(10 + i % 13)).collect();
        let file = |packets: &[Vec<u8>], length| {
            let mut writer = Writer::new(opus::Config::new(2, 312).unwrap());
            for packet in packets {
                writer.push(packet).unwrap();
            }
            let mut file = Vec::new();
            writer.finish(Some(length), &mut file).unwrap();
            file
        };
        let length = 60 * 960 - 312 - 500;
        let expected = file(&packets, length);
        let mut writer = Writer::new(opus::Config::new(2, 312).unwrap());
        for packet in &packets[..40] {
            writer.push(packet).unwrap();
        }
        let mut mp4 = Vec::new();
        // Past the packets, then before the last: refused, writing nothing.
        for wrong in [length, 20 * 960] {
            let refused = writer.finish(Some(wrong), &mut mp4).unwrap_err();
            let FinishError::End(EndError::Length(error)) = refused.error() else {
                panic!("{refused:?}");
            };
            assert_eq!((error.length, error.samples), (wrong, 40 * 960 - 312));
            assert_eq!(refused.to_string(), refused.error().to_string());
            assert!(mp4.is_empty());
            writer = refused.into_writer();
        }
        assert_eq!(writer.samples(), 40 * 960);
        for packet in &packets[40..] {
            writer.push(packet).unwrap();
        }
        writer.finish(Some(length), &mut mp4).unwrap();
        assert!(mp4 == expected);
        // Of FLAC, whose length is to be every sample.
        let config = flac::Config::from_streaminfo(&streaminfo(1000, 1000, 44_100, 2, 16)).unwrap();
        let frames = [flac_frame(1000, 40), flac_frame(1000, 40), flac_frame(7, 9)];
        let mut writer = Writer::new(config.clone());
        for frame in &frames {
            writer.push(frame).unwrap();
        }
        let mut expected = Vec::new();
        let writer = (writer.finish(Some(2006), &mut expected).unwrap_err()).into_writer();
        writer.finish(Some(2007), &mut expected).unwrap();
        let mut writer = Writer::new(config);
        for frame in &frames {
            writer.push(frame).unwrap();
        }
        let mut file = Vec::new();
        writer.finish(None, &mut file).unwrap();
        assert!(file == expected);
    }

    /// An output that fails gives the writer back, which can write the
    /// file again, whole, to another.
    #[test]
    fn a_failed_output_gives_the_writer_back_to_write_again() {
        struct Failing(usize);
        impl Write for Failing {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.0 == 0 {
                    return Err(io::Error::other("full"));
                }
                let n = bytes.len().min(self.0);
                self.0 -= n;
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut writer = Writer::new(opus::Config::new(1, 312).unwrap());
        for size in [10, 20, 30] {
            writer.push(&opus_packet(size)).unwrap();
        }
        let refused = writer.finish(Some(2000), &mut Failing(100)).unwrap_err();
        assert!(matches!(refused.error(), FinishError::Io(_)), "{refused}");
        let source = std::error::Error::source(&refused).unwrap();
        assert_eq!(source.to_string(), "full");
        let mut file = Vec::new();
        refused.into_writer().finish(Some(2000), &mut file).unwrap();
        let mut writer = Writer::new(opus::Config::new(1, 312).unwrap());
        for size in [10, 20, 30] {
            writer.push(&opus_packet(size)).unwrap();
        }
        let mut expected = Vec::new();
        writer.finish(Some(2000), &mut expected).unwrap();
        assert!(file == expected);
    }

    #[test]
    fn packets_of_another_codec_are_refused() {
        let mut writer = Writer::new(opus::Config::new(1, 312).unwrap());
        assert_eq!(writer.push(&[]), Err(PacketError::OpusPacket));
        let config = flac::Config::from_streaminfo(&streaminfo(1000, 1000, 44_100, 2, 16)).unwrap();
        let mut writer = Writer::new(config);
        assert_eq!(writer.push(&opus_packet(10)), Err(PacketError::FlacFrame));
        assert_eq!(writer.samples(), 0);
    }

    /// The file of chelys's own AAC encoder of `pcm`, stereo at 44.1 kHz at
    /// a variable rate, and its raw frames and configuration.
    #[cfg(feature = "aac")]
    pub(crate) fn chelys_aac(pcm: &[f32]) -> (Vec<u8>, Vec<Vec<u8>>, Vec<u8>) {
        use chelys_aac::{Config, Framing, Rate};
        let config = Config::new(
            44_100,
            2,
            Rate::Variable {
                noise_offset_db: 0.0,
            },
        );
        let mut encoder = crate::aac::encode::Encoder::new(config).unwrap();
        encoder.encode_interleaved(pcm).unwrap();
        let mut file = Vec::new();
        encoder.finish(&mut file).unwrap();
        let mut raw = chelys_aac::Encoder::new(config.framing(Framing::Raw)).unwrap();
        let asc = raw.audio_specific_config();
        let mut frames: Vec<Vec<u8>> = Vec::new();
        let mut sink = |frame: &[u8]| frames.push(frame.to_vec());
        raw.encode_interleaved(pcm, &mut sink).unwrap();
        raw.finish(&mut sink);
        (file, frames, asc)
    }

    #[cfg(feature = "aac")]
    pub(crate) fn tone(len: usize) -> Vec<f32> {
        (0..2 * len)
            .map(|i| ((i / 2) as f32 * 0.04 + (i % 2) as f32).sin() * 0.3)
            .collect()
    }

    /// chelys's own frames, given as packets with their delay, make the
    /// file that its encoder makes, at a variable rate, whose avgBitrate is
    /// 0 either way.
    #[test]
    #[cfg(feature = "aac")]
    fn aac_packets_make_the_file_of_chelys_s_own_encoder() {
        for len in [0, 1, 5000, 44_100] {
            let (expected, frames, asc) = chelys_aac(&tone(len));
            let config =
                aac::Config::from_audio_specific_config(&asc, Some(chelys_aac::DELAY as u32))
                    .unwrap();
            let mut writer = Writer::new(config);
            for frame in &frames {
                writer.push(frame).unwrap();
            }
            let mut file = Vec::new();
            writer.finish(Some(len as u64), &mut file).unwrap();
            assert!(file == expected, "{len}");
        }
    }

    #[test]
    fn aac_packets_of_no_delay_present_every_sample() {
        let config = aac::Config::from_audio_specific_config(&[0x11, 0x90], None).unwrap();
        assert_eq!((config.sample_rate(), config.channels()), (48_000, 2));
        let mut writer = Writer::new(config);
        let packets = [vec![0x21; 30], vec![0x21; 40], vec![0x21; 50]];
        for packet in &packets {
            writer.push(packet).unwrap();
        }
        assert_eq!(writer.push(&[]), Err(PacketError::AacEmpty));
        assert_eq!(writer.samples(), 3 * 1024);
        let mut file = Vec::new();
        writer.finish(None, &mut file).unwrap();
        assert_eq!(find(&file, &[b"ftyp"]).payload, b"mp42\0\0\0\0mp42isom");
        assert_eq!(find(&file, &[b"mdat"]).payload, packets.concat());
        assert_eq!(
            children(&find(&file, &[b"moov", b"trak"])).kinds(),
            ["tkhd", "mdia"]
        );
        assert_eq!(stbl(&file, b"stts"), [1, 3, 1024]);
        let tkhd = find(&file, &[b"moov", b"trak", b"tkhd"]);
        assert_eq!(u32_at(tkhd.payload, 20), 3 * 1024);
        // Every packet in the pre-roll group, of one packet.
        let stbl_box = find(&file, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]);
        assert_eq!(
            children(&stbl_box).kinds(),
            ["stsd", "stts", "stsc", "stsz", "stco", "sbgp", "sgpd"]
        );
        // A length short of every sample is refused, as for FLAC.
        let config = aac::Config::from_audio_specific_config(&[0x11, 0x90], None).unwrap();
        let mut writer = Writer::new(config);
        writer.push(&packets[0]).unwrap();
        let refused = writer.finish(Some(1000), &mut file).unwrap_err();
        assert!(matches!(refused.error(), FinishError::End(_)), "{refused}");
    }

    #[test]
    fn an_alac_file_gives_each_packet_its_duration() {
        let cookie = crate::alac::tests::cookie(4096, 16, 2, 44_100);
        let mut writer = Writer::new(alac::Config::from_magic_cookie(&cookie).unwrap());
        let packets = [vec![0x20; 300], vec![0x20; 310], vec![0x20; 50]];
        writer.push(&packets[0]).unwrap();
        writer.push_with_duration(&packets[1], 4096).unwrap();
        writer.push_with_duration(&packets[2], 942).unwrap();
        assert_eq!(writer.push(&[]), Err(PacketError::AlacEmpty));
        assert_eq!(
            writer.push_with_duration(&packets[0], 0),
            Err(PacketError::ZeroDuration)
        );
        assert_eq!(writer.samples(), 2 * 4096 + 942);
        let mut file = Vec::new();
        writer.finish(Some(2 * 4096 + 942), &mut file).unwrap();
        assert_eq!(find(&file, &[b"ftyp"]).payload, b"mp42\0\0\0\0mp42isom");
        assert_eq!(find(&file, &[b"mdat"]).payload, packets.concat());
        assert_eq!(
            children(&find(&file, &[b"moov", b"trak"])).kinds(),
            ["tkhd", "mdia"]
        );
        assert_eq!(stbl(&file, b"stts"), [2, 2, 4096, 1, 942]);
        let stbl_box = find(&file, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]);
        assert_eq!(
            children(&stbl_box).kinds(),
            ["stsd", "stts", "stsc", "stsz", "stco"]
        );
        // The sample description as the cookie document lays it out.
        let stsd = find(
            &file,
            &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"],
        );
        let expected = [
            &[0, 0, 0, 0][..],           // version, flags
            &[0, 0, 0, 1],               // entry count
            &(36u32 + 36).to_be_bytes(), // sample entry size
            b"alac",
            &[0; 6],  // reserved
            &[0, 1],  // dref index
            &[0; 8],  // reserved
            &[0, 2],  // channel count
            &[0, 16], // sample size
            &[0, 0],  // predefined
            &[0, 0],  // reserved
            &(44_100u32 << 16).to_be_bytes(),
            &36u32.to_be_bytes(), // ALAC specific info size
            b"alac",
            &[0, 0, 0, 0], // version flags
            &cookie,
        ]
        .concat();
        assert_eq!(stsd.payload, expected);
    }

    #[test]
    fn a_duration_other_than_the_one_read_is_refused() {
        let config = flac::Config::from_streaminfo(&streaminfo(1000, 1000, 44_100, 2, 16)).unwrap();
        let mut writer = Writer::new(config);
        writer
            .push_with_duration(&flac_frame(1000, 40), 1000)
            .unwrap();
        assert_eq!(
            writer.push_with_duration(&flac_frame(1000, 40), 999),
            Err(PacketError::Duration {
                given: 999,
                read: 1000
            })
        );
        let config = aac::Config::from_audio_specific_config(&[0x11, 0x90], None).unwrap();
        let mut writer = Writer::new(config);
        assert_eq!(
            writer.push_with_duration(&[0x21; 30], 960),
            Err(PacketError::Duration {
                given: 960,
                read: 1024
            })
        );
        assert_eq!(writer.samples(), 0);
    }

    #[test]
    fn no_packets_make_a_track_of_no_samples() {
        let mut file = Vec::new();
        Writer::new(opus::Config::new(1, 312).unwrap())
            .finish(None, &mut file)
            .unwrap();
        assert_eq!(
            children(&find(&file, &[b"moov", b"trak"])).kinds(),
            ["tkhd", "mdia"]
        );
        assert_eq!(stbl(&file, b"stts"), [0]);
    }
}

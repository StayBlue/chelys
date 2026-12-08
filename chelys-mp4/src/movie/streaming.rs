// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The file written as its samples come, its `MovieBox` last: its
//! `FileTypeBox`, then the samples in `MediaDataBox`es, then the `MovieBox`
//! whose sample tables describe them, so that only their sizes and
//! durations are kept until the end, not the samples. A `MovieBox` "Normally"
//! comes "close to the beginning or end of the file, though this is not
//! required" (clause 8.2.1.1), and only the `FileTypeBox` has to come before
//! the others (clause 7.3.4).
//!
//! An output that cannot be sought, as a pipe, takes the samples in chunks,
//! each in a `MediaDataBox` of its own, whose header gives its size: a
//! chunk is gathered in a buffer, and written once it holds a second of
//! samples, or as many bytes as the buffer holds. An output that can be
//! sought takes the samples as they come, in one chunk, in one
//! `MediaDataBox`, whose header is written once its size is known.

use std::io::{self, Seek, SeekFrom, Write};

use super::{AudioTrack, Brands, Samples, file_type_box, push_run, whole_movie_box};
use crate::boxes::{self, write_box};

/// The most bytes that a chunk gathers before it is written to an output
/// that cannot be sought: 1 MiB, a second of a stream of 8 Mbit/s.
pub const CHUNK_BYTES: usize = 1 << 20;

/// The room left before the samples in an output that can be sought, for
/// the header of their `MediaDataBox`: 16 bytes, a header with a 64-bit
/// `largesize` (clause 4.2.2), or, where the box's size holds 32 bits, a
/// `FreeSpaceBox` of 8 bytes (clause 8.1.2) and the compact header, so
/// that the samples start in the same place either way.
const RESERVED: usize = 16;

/// The file of a track whose samples are written to `W` as they come.
pub struct StreamingFile<W> {
    out: Output<W>,
    /// How the samples are laid out.
    layout: Layout<W>,
    /// The track's `FileTypeBox`.
    brands: Brands,
    /// The track's timescale, which sets the chunks' duration.
    timescale: u32,
    state: State,
    sizes: Vec<u32>,
    /// The runs of samples that last as long, as the `TimeToSampleBox`
    /// gives them.
    durations: Vec<(u32, u32)>,
    chunks: Chunks,
}

/// The output, and the bytes written to it of the file.
struct Output<W> {
    out: W,
    written: u64,
}

impl<W: Write> Output<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.out.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(())
    }
}

/// The chunks written, as the `SampleToChunkBox` gives them: the runs of
/// chunks of as many samples, each its first chunk, from 1, and its
/// samples, and the number of chunks.
#[derive(Default)]
struct Chunks {
    runs: Vec<(u32, u32)>,
    count: u32,
}

impl Chunks {
    /// Counts a chunk of `samples` written.
    fn add(&mut self, samples: u32) {
        self.count += 1;
        if self.runs.last().map(|&(_, per_chunk)| per_chunk) != Some(samples) {
            self.runs.push((self.count, samples));
        }
    }
}

enum Layout<W> {
    /// Chunks, each in a `MediaDataBox`, gathered by the chunker.
    Chunked(Chunker),
    /// One chunk, in one `MediaDataBox`, whose header is written over the
    /// room left for it, seeking with `seek`.
    Seekable {
        seek: fn(&mut W, SeekFrom) -> io::Result<u64>,
        /// Where the file starts in the output.
        start: u64,
    },
}

/// Gathers the samples of a chunk, and writes it, in a `MediaDataBox` of
/// its own, once it ends.
#[derive(Default)]
struct Chunker {
    buffer: Vec<u8>,
    /// The samples in `buffer`.
    buffered: u32,
    /// The samples that a chunk is to hold, set by the first sample's
    /// duration, and lowered where a chunk of as many would pass
    /// [`CHUNK_BYTES`].
    per_chunk: u32,
}

impl Chunker {
    /// Takes the next sample, of `duration` in `timescale`, and writes the
    /// chunks it ends to `out`, counting them in `chunks`.
    fn push<W: Write>(
        &mut self,
        sample: &[u8],
        duration: u32,
        timescale: u32,
        out: &mut Output<W>,
        chunks: &mut Chunks,
    ) -> io::Result<()> {
        if self.per_chunk == 0 {
            // Spec gap: the standard leaves how samples are grouped into
            // chunks to the writer (see `write_file` in `progressive`).
            // Each chunk is written once it ends, in its own MediaDataBox,
            // so that the buffer holds one chunk: a second of samples, of
            // the first's duration, as a fragmented file's fragments are,
            // and at most CHUNK_BYTES. A number of samples, not a duration,
            // keeps the SampleToChunkBox to a run of full chunks and the
            // last, however the samples' durations vary, as long as a
            // chunk's samples fit the buffer. Where they do not, each chunk
            // ended early at CHUNK_BYTES lowers the number for the chunks
            // after it, a run more each time, fewer times than the first
            // number; and each sample over CHUNK_BYTES adds up to three
            // runs: the chunk it ends early, its own, and the full chunks
            // after it.
            //
            // Settled by decoding with ffmpeg, GStreamer (`qtdemux`, with
            // `avdec_aac`, `flacdec`, `opusdec` or `avdec_alac`, and
            // `audiosegmentclip`) and, of AAC, FAAD2 (black box): each reads
            // the chunks through their MediaDataBoxes to the MovieBox after
            // them, of chunks lowered for CHUNK_BYTES too, and decodes them
            // to exactly what it decodes of the file written whole (see
            // `aac_streamed_by_the_encoder_decodes_as_written_whole`,
            // `aac_packets_streamed_decode_as_written_whole`,
            // `flac_streamed_decodes_as_written_whole`,
            // `alac_streamed_decodes_as_written_whole` and
            // `opus_streamed_decodes_as_written_whole` in
            // chelys-conformance's `mp4_streaming`).
            self.per_chunk = timescale.div_ceil(duration.max(1)).max(1);
        }
        if sample.len() > CHUNK_BYTES {
            // A sample that no chunk of the buffer holds is a chunk of its
            // own, written as it is.
            self.end(out, chunks)?;
            out.write(&boxes::media_data_header(sample.len() as u64))?;
            out.write(sample)?;
            chunks.add(1);
            return Ok(());
        }
        if self.buffer.len() + sample.len() > CHUNK_BYTES {
            // The chunk ends before it passes the buffer, and those after
            // it hold as many samples, so that the chunks keep few runs.
            self.per_chunk = self.buffered;
            self.end(out, chunks)?;
        }
        let len = self.buffer.len() + sample.len();
        if len > self.buffer.capacity() {
            // As a vector grows, but not past the cap.
            let capacity = len.max(2 * self.buffer.capacity()).min(CHUNK_BYTES);
            self.buffer.reserve_exact(capacity - self.buffer.len());
        }
        self.buffer.extend_from_slice(sample);
        self.buffered += 1;
        if self.buffered == self.per_chunk {
            self.end(out, chunks)?;
        }
        Ok(())
    }

    /// Writes the chunk gathered, if it has a sample, in its
    /// `MediaDataBox`, and keeps the buffer, empty, for the next.
    fn end<W: Write>(&mut self, out: &mut Output<W>, chunks: &mut Chunks) -> io::Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        out.write(&boxes::media_data_header(self.buffer.len() as u64))?;
        out.write(&self.buffer)?;
        chunks.add(std::mem::take(&mut self.buffered));
        self.buffer.clear();
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Nothing is written yet.
    New,
    /// The `FileTypeBox` is written, and the room for a `MediaDataBox`'s
    /// header where the output is sought.
    Started,
    /// The output failed, of this kind: the file is not to be written
    /// further.
    Failed(io::ErrorKind),
}

impl<W: Write> StreamingFile<W> {
    /// A file of a track of `brands` and `timescale`, whose samples are
    /// written in chunks to `out`, which need not be seekable.
    pub fn new(brands: Brands, timescale: u32, out: W) -> Self {
        Self::with(brands, timescale, out, Layout::Chunked(Chunker::default()))
    }

    /// A file of a track of `brands` and `timescale`, whose samples are
    /// written to `out` as they come, and their `MediaDataBox`'s header
    /// over the start of them once they end.
    pub fn new_seekable(brands: Brands, timescale: u32, out: W) -> Self
    where
        W: Seek,
    {
        let layout = Layout::Seekable {
            seek: W::seek,
            start: 0,
        };
        Self::with(brands, timescale, out, layout)
    }

    fn with(brands: Brands, timescale: u32, out: W, layout: Layout<W>) -> Self {
        Self {
            out: Output { out, written: 0 },
            layout,
            brands,
            timescale,
            state: State::New,
            sizes: Vec::new(),
            durations: Vec::new(),
            chunks: Chunks::default(),
        }
    }

    /// The sizes of the samples taken.
    pub fn sizes(&self) -> &[u32] {
        &self.sizes
    }

    pub fn get_ref(&self) -> &W {
        &self.out.out
    }

    pub fn into_inner(self) -> W {
        self.out.out
    }

    /// An error if the output failed before, as the file cannot be
    /// written further.
    pub fn check(&self) -> io::Result<()> {
        match self.state {
            State::Failed(kind) => Err(io::Error::new(kind, "the output failed earlier")),
            State::New | State::Started => Ok(()),
        }
    }

    /// Runs `write`, and marks the file failed if it fails.
    fn guard<T>(&mut self, write: impl FnOnce(&mut Self) -> io::Result<T>) -> io::Result<T> {
        self.check()?;
        let result = write(self);
        if let Err(error) = &result {
            self.state = State::Failed(error.kind());
        }
        result
    }

    /// Writes the `FileTypeBox`, and where the output is sought, the room
    /// for the `MediaDataBox`'s header, if they are not written yet: before
    /// the first sample, or of a file of none, before the `MovieBox`.
    fn start(&mut self, samples: bool) -> io::Result<()> {
        if self.state != State::New {
            return Ok(());
        }
        if let Layout::Seekable { seek, start } = &mut self.layout {
            *start = seek(&mut self.out.out, SeekFrom::Current(0))?;
        }
        self.out.write(&file_type_box(&self.brands))?;
        // Spec reading: a file of no samples has no MediaDataBox, which "A
        // presentation may contain zero or more" of (clause 8.1.1.1), where
        // the file written whole has an empty one. Settled by decoding
        // with ffmpeg and GStreamer (`qtdemux` and `avdec_alac`; black box):
        // ffmpeg decodes it to no sample, as it does the file written whole,
        // and GStreamer finds no stream it can play in either (see
        // `files_of_no_packet_and_of_one_decode_as_written_whole` in
        // chelys-conformance's `mp4_streaming`).
        if samples && matches!(self.layout, Layout::Seekable { .. }) {
            // A FreeSpaceBox of the room, which the header replaces.
            let mut room = Vec::with_capacity(RESERVED);
            write_box(&mut room, b"free", |out| out.resize(RESERVED, 0));
            self.out.write(&room)?;
        }
        self.state = State::Started;
        Ok(())
    }

    /// Takes the next sample, of `duration`, and writes it, or gathers it
    /// into the chunk it is in.
    ///
    /// # Panics
    ///
    /// If the sample reaches 4 GiB.
    pub fn push(&mut self, sample: &[u8], duration: u32) -> io::Result<()> {
        let size = u32::try_from(sample.len()).expect("a packet under 4 GiB");
        self.guard(|file| {
            file.start(true)?;
            match &mut file.layout {
                Layout::Chunked(chunker) => {
                    let timescale = file.timescale;
                    chunker.push(sample, duration, timescale, &mut file.out, &mut file.chunks)?;
                }
                Layout::Seekable { .. } => file.out.write(sample)?,
            }
            file.sizes.push(size);
            push_run(&mut file.durations, duration);
            Ok(())
        })
    }

    /// Writes the chunk gathered, then the `MovieBox` of `track`, which
    /// presents `length` samples after its delay, as
    /// [`whole_movie_box`] does, and where the output is sought, the
    /// `MediaDataBox`'s header in the room left for it; and flushes the
    /// output. `track` is the one the file was made for, but for the
    /// fields its sample entry gives of the samples, such as bitrates.
    ///
    /// # Errors
    ///
    /// If the output fails, or failed before, or does not take a write
    /// where it is sought, as a file opened for appending does.
    pub fn finish(&mut self, track: &AudioTrack, length: u64) -> io::Result<()> {
        debug_assert_eq!(track.timescale, self.timescale);
        self.guard(|file| {
            file.start(false)?;
            let file_type = file_type_box(&file.brands).len() as u64;
            // The one chunk of the seekable file's samples, if any, and
            // where it starts.
            let one = [(1, file.sizes.len() as u32)];
            let (chunks, count, first, headed): (&[_], _, _, _) = match &mut file.layout {
                Layout::Chunked(chunker) => {
                    chunker.end(&mut file.out, &mut file.chunks)?;
                    (&file.chunks.runs, file.chunks.count, file_type, true)
                }
                Layout::Seekable { .. } if file.sizes.is_empty() => (&[], 0, 0, false),
                Layout::Seekable { .. } => (&one, 1, file_type + RESERVED as u64, false),
            };
            let samples = Samples {
                durations: &file.durations,
                sizes: &file.sizes,
                chunks,
                chunk_offsets: chunk_offsets(first, &file.sizes, chunks, count, headed),
            };
            let movie = whole_movie_box(track, &samples, length);
            let media_end = file.out.written;
            file.out.write(&movie)?;
            if let Layout::Seekable { seek, start } = &file.layout {
                if count > 0 {
                    let header = media_data_header_in_room(media_end - first);
                    let out = &mut file.out.out;
                    seek(out, SeekFrom::Start(start + first - RESERVED as u64))?;
                    out.write_all(&header)?;
                    if seek(out, SeekFrom::Current(0))? != start + first {
                        return Err(io::Error::other(
                            "the output wrote elsewhere than where it was sought, \
                             as a file opened for appending does",
                        ));
                    }
                    seek(out, SeekFrom::Start(start + file.out.written))?;
                }
            }
            file.out.out.flush()
        })
    }
}

/// Where each chunk of `chunks`, its runs, of `count` chunks of samples of
/// `sizes`, starts, from the file's start: the first at `first`, and each
/// after the one before, and where `headed`, after a `MediaDataBox`'s
/// header of its own, `first` then being where that of the first starts.
fn chunk_offsets<'a>(
    first: u64,
    sizes: &'a [u32],
    chunks: &'a [(u32, u32)],
    count: u32,
    headed: bool,
) -> impl Iterator<Item = u64> + Clone + 'a {
    let per_chunk = (chunks.iter().enumerate()).flat_map(move |(i, &(first_chunk, per_chunk))| {
        let next = chunks.get(i + 1).map_or(count + 1, |run| run.0);
        (first_chunk..next).map(move |_| per_chunk)
    });
    let mut sizes = sizes.iter();
    let mut at = first;
    per_chunk.map(move |per_chunk| {
        let payload: u64 = (sizes.by_ref().take(per_chunk as usize))
            .map(|&size| u64::from(size))
            .sum();
        if headed {
            at += boxes::media_data_header(payload).len() as u64;
        }
        let offset = at;
        at += payload;
        offset
    })
}

/// The 16 bytes of room before a `MediaDataBox`'s `payload_len` bytes: a
/// `FreeSpaceBox` of 8 bytes and the box's compact header, or where its
/// size passes 32 bits, its header with a 64-bit `largesize`.
fn media_data_header_in_room(payload_len: u64) -> [u8; RESERVED] {
    // Settled by decoding with ffmpeg, GStreamer (`qtdemux`, with its
    // decoders as in `Chunker::push`) and, of AAC, FAAD2 (black box): each
    // reads past the FreeSpaceBox and the compact header to the MovieBox,
    // and decodes the samples to exactly what it decodes of the file written
    // whole (see the tests named in `Chunker::push`). ffmpeg and GStreamer
    // (`qtdemux` and `checksumsink`) read past the 64-bit header too, to the
    // MovieBox (see `files_past_4_gib_give_64_bit_offsets` in
    // chelys-conformance's `mp4_streaming`).
    let header = boxes::media_data_header(payload_len);
    let mut room = [0; RESERVED];
    match header.len() {
        RESERVED => room.copy_from_slice(&header),
        _ => {
            let mut free = Vec::with_capacity(8);
            write_box(&mut free, b"free", |_| {});
            room[..8].copy_from_slice(&free);
            room[8..].copy_from_slice(&header);
        }
    }
    room
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::boxes::read::{FourCcs, boxes, find, u32_at};
    use crate::movie::tests::track;

    /// The words of the payload of `kind` in the sample table of `moov`,
    /// a file or the `MovieBox` alone, after its version and flags.
    pub fn table(moov: &[u8], kind: &[u8; 4]) -> Vec<u32> {
        let path = [b"moov", b"trak", b"mdia", b"minf", b"stbl", kind];
        let payload = find(moov, &path).payload;
        (4..payload.len())
            .step_by(4)
            .map(|at| u32_at(payload, at))
            .collect()
    }

    /// The `stsc` entries of `moov`: each first chunk and samples per
    /// chunk.
    pub fn chunk_runs(moov: &[u8]) -> Vec<(u32, u32)> {
        let words = table(moov, b"stsc");
        assert_eq!(words[0] as usize * 3, words.len() - 1);
        (words[1..].chunks(3))
            .map(|entry| {
                assert_eq!(entry[2], 1, "sample_description_index");
                (entry[0], entry[1])
            })
            .collect()
    }

    /// The chunk offsets of `moov`, of its `stco` or its `co64`.
    pub fn chunk_offsets(moov: &[u8]) -> Vec<u64> {
        let stbl = find(moov, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]);
        let tables = boxes(stbl.payload, 0);
        let large = tables.iter().any(|b| &b.kind == b"co64");
        let kind = if large { b"co64" } else { b"stco" };
        let payload = find(moov, &[b"moov", b"trak", b"mdia", b"minf", b"stbl", kind]).payload;
        let count = u32_at(payload, 4) as usize;
        let width = if large { 8 } else { 4 };
        assert_eq!(payload.len(), 8 + count * width);
        (0..count)
            .map(|i| {
                let at = 8 + i * width;
                let bytes = &payload[at..at + width];
                bytes.iter().fold(0, |n, &b| (n << 8) | u64::from(b))
            })
            .collect()
    }

    /// The boxes of the `MovieBox` that do not give where the samples are,
    /// each its path and payload: all but the `SampleToChunkBox` and the
    /// chunk offsets.
    pub fn movie_but_chunks(file: &[u8]) -> Vec<(String, Vec<u8>)> {
        let stbl = [b"moov", b"trak", b"mdia", b"minf", b"stbl"];
        let mut found = Vec::new();
        for path in [
            &[b"moov", b"mvhd"][..],
            &[b"moov", b"trak", b"tkhd"],
            &[b"moov", b"trak", b"mdia", b"mdhd"],
            &[b"moov", b"trak", b"mdia", b"hdlr"],
            &[b"moov", b"trak", b"mdia", b"minf", b"smhd"],
            &[b"moov", b"trak", b"mdia", b"minf", b"dinf"],
        ] {
            found.push((format!("{path:?}"), find(file, path).payload.to_vec()));
        }
        let trak = find(file, &[b"moov", b"trak"]);
        if let Some(edts) = boxes(trak.payload, 0).iter().find(|b| &b.kind == b"edts") {
            found.push(("edts".to_owned(), edts.payload.to_vec()));
        }
        for table in boxes(find(file, &stbl).payload, 0) {
            if !matches!(&table.kind, b"stsc" | b"stco" | b"co64") {
                let kind = String::from_utf8_lossy(&table.kind).into_owned();
                found.push((kind, table.payload.to_vec()));
            }
        }
        found
    }

    /// The samples of `file`, as its sample tables give them.
    pub fn samples_of(file: &[u8]) -> Vec<Vec<u8>> {
        let stsz = table(file, b"stsz");
        let sizes: Vec<u32> = match stsz[0] {
            0 => stsz[2..].to_vec(),
            size => vec![size; stsz[1] as usize],
        };
        assert_eq!(sizes.len(), stsz[1] as usize);
        let runs = chunk_runs(file);
        let offsets = chunk_offsets(file);
        let mut sizes = sizes.into_iter();
        let mut samples = Vec::new();
        for (chunk, &offset) in offsets.iter().enumerate() {
            let chunk = chunk as u32 + 1;
            let per_chunk = (runs.iter().rev())
                .find(|&&(first, _)| first <= chunk)
                .expect("a run of the chunk")
                .1;
            let mut at = offset as usize;
            for size in sizes.by_ref().take(per_chunk as usize) {
                samples.push(file[at..at + size as usize].to_vec());
                at += size as usize;
            }
        }
        assert!(sizes.next().is_none(), "samples past the chunks");
        samples
    }

    /// The file of `samples` of 1024 samples each, chunked or sought.
    fn write(seekable: bool, samples: &[Vec<u8>], length: u64) -> Vec<u8> {
        let track = track(44_100);
        let mut out = io::Cursor::new(Vec::new());
        let mut file = if seekable {
            StreamingFile::new_seekable(track.brands, track.timescale, &mut out)
        } else {
            StreamingFile::new(track.brands, track.timescale, &mut out)
        };
        for sample in samples {
            file.push(sample, 1024).unwrap();
        }
        file.finish(&track, length).unwrap();
        out.into_inner()
    }

    fn samples(count: usize) -> Vec<Vec<u8>> {
        (0..count).map(|i| vec![i as u8; 100 + i % 7]).collect()
    }

    /// Chunks of a second, 44 frames at 44.1 kHz, each its own `mdat`,
    /// then the `MovieBox`: its `stsc` gives a run of full chunks and the
    /// last, and its `stco` where each starts.
    #[test]
    fn a_chunked_file_has_an_mdat_for_each_second() {
        let samples = samples(100);
        let file = write(false, &samples, 100 * 1024 - 2000);
        assert_eq!(
            boxes(&file, 0).kinds(),
            ["ftyp", "mdat", "mdat", "mdat", "moov"]
        );
        assert_eq!(chunk_runs(&file), [(1, 44), (3, 12)]);
        let mdats: Vec<_> = (boxes(&file, 0).into_iter())
            .filter(|b| &b.kind == b"mdat")
            .collect();
        let offsets = chunk_offsets(&file);
        assert_eq!(offsets.len(), 3);
        for (mdat, offset) in mdats.iter().zip(&offsets) {
            assert_eq!(mdat.start as u64 + 8, *offset);
        }
        assert_eq!(samples_of(&file), samples);
        assert_eq!(table(&file, b"stts"), [1, 100, 1024]);
    }

    /// The seekable file's one `mdat` follows a `free` box of 8 bytes, the
    /// room left for a header of 16.
    #[test]
    fn a_seekable_file_has_one_mdat_after_a_free_box() {
        let samples = samples(100);
        let file = write(true, &samples, 100 * 1024 - 2000);
        assert_eq!(boxes(&file, 0).kinds(), ["ftyp", "free", "mdat", "moov"]);
        assert_eq!(find(&file, &[b"free"]).payload, []);
        let mdat = find(&file, &[b"mdat"]);
        assert_eq!(mdat.payload, samples.concat());
        assert_eq!(chunk_runs(&file), [(1, 100)]);
        assert_eq!(chunk_offsets(&file), [mdat.start as u64 + 8]);
        assert_eq!(samples_of(&file), samples);
    }

    /// A file of no samples has neither `mdat` nor room for one.
    #[test]
    fn no_samples_make_a_file_of_ftyp_and_moov() {
        for seekable in [false, true] {
            let file = write(seekable, &[], 0);
            assert_eq!(boxes(&file, 0).kinds(), ["ftyp", "moov"], "{seekable}");
            assert_eq!(table(&file, b"stsc"), [0]);
            assert_eq!(table(&file, b"stco"), [0]);
        }
    }

    /// However long a stream of samples of a duration, its tables keep
    /// few entries but the sizes, and the buffer stays under its cap.
    #[test]
    fn a_long_stream_keeps_few_runs_and_a_bounded_buffer() {
        let track = track(44_100);
        let mut file = StreamingFile::new(track.brands, track.timescale, io::sink());
        let sample = vec![0x21; 700];
        for i in 0..200_000 {
            file.push(&sample[..600 + i % 100], 1024).unwrap();
            let Layout::Chunked(chunker) = &file.layout else {
                unreachable!()
            };
            assert!(chunker.buffer.capacity() <= CHUNK_BYTES);
        }
        file.push(&sample, 1000).unwrap();
        file.finish(&track, 0).unwrap();
        assert_eq!(file.durations, [(200_000, 1024), (1, 1000)]);
        assert_eq!(file.chunks.runs, [(1, 44), (4546, 21)]);
        assert_eq!(file.sizes.len(), 200_001);
    }

    /// Samples that would pass the cap end their chunk early, and the
    /// chunks after it hold as many; one past the cap is a chunk of its
    /// own, which the buffer does not hold.
    #[test]
    fn the_buffer_never_passes_its_cap() {
        let track = track(48_000);
        let mut out = Vec::new();
        let mut file = StreamingFile::new(track.brands, track.timescale, &mut out);
        let big = vec![0x5a; 300_000];
        let huge = vec![0xa5; CHUNK_BYTES + 1];
        let mut pushed = Vec::new();
        for i in 0..20 {
            let sample = if i == 9 { &huge } else { &big };
            file.push(sample, 1024).unwrap();
            pushed.push(sample.clone());
            let Layout::Chunked(chunker) = &file.layout else {
                unreachable!()
            };
            assert!(chunker.buffer.capacity() <= CHUNK_BYTES, "{i}");
        }
        file.finish(&track, 0).unwrap();
        // 3 of 300 000 bytes to each chunk; the 10th sample alone, after
        // the chunk of the 7th to 9th; then 3 each again.
        assert_eq!(chunk_runs(&out), [(1, 3), (4, 1), (5, 3), (8, 1)]);
        assert_eq!(samples_of(&out), pushed);
    }

    /// An output that discards what it is given but the bytes of
    /// structure, and can be sought, as a file past 4 GiB of samples would
    /// be, without holding them.
    #[derive(Default)]
    struct Sparse {
        at: u64,
        len: u64,
        /// The writes of fewer than 1 MiB, each where it was made.
        kept: Vec<(u64, Vec<u8>)>,
    }

    impl Write for Sparse {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() < 1 << 20 {
                self.kept.push((self.at, bytes.to_vec()));
            }
            self.at += bytes.len() as u64;
            self.len = self.len.max(self.at);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Seek for Sparse {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.at = match to {
                SeekFrom::Start(at) => at,
                SeekFrom::Current(by) => self.at.checked_add_signed(by).unwrap(),
                SeekFrom::End(by) => self.len.checked_add_signed(by).unwrap(),
            };
            Ok(self.at)
        }
    }

    impl Sparse {
        /// The bytes kept from `at` on, the last written there.
        fn at(&self, at: u64) -> &[u8] {
            &(self.kept.iter().rev())
                .find(|(start, _)| *start == at)
                .expect("a write there")
                .1
        }
    }

    /// 65 samples of 64 MiB, more than 4 GiB: a chunked file gives their
    /// offsets in a `co64`, each past the `mdat` header of its own chunk,
    /// and a seekable file gives its one `mdat` a 64-bit size.
    #[test]
    fn samples_past_4_gib_take_64_bit_offsets_and_sizes() {
        let track = track(48_000);
        let sample = vec![0x21; 64 << 20];
        let payload = 65 * sample.len() as u64;
        let ftyp = file_type_box(&track.brands).len() as u64;

        let mut out = Sparse::default();
        let mut file = StreamingFile::new(track.brands, track.timescale, &mut out);
        for _ in 0..65 {
            file.push(&sample, 1024).unwrap();
        }
        file.finish(&track, 65 * 1024 - 1024).unwrap();
        let moov_at = ftyp + 65 * (8 + sample.len() as u64);
        assert_eq!(out.len, moov_at + out.at(moov_at).len() as u64);
        let moov = out.at(moov_at);
        let stbl = find(moov, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]);
        assert_eq!(
            boxes(stbl.payload, 0).kinds(),
            ["stsd", "stts", "stsc", "stsz", "co64", "sbgp", "sgpd"]
        );
        let expected: Vec<u64> = (0..65)
            .map(|i| ftyp + 8 + i * (8 + sample.len() as u64))
            .collect();
        assert_eq!(chunk_offsets(moov), expected);
        assert!(expected[64] > u64::from(u32::MAX));
        assert_eq!(chunk_runs(moov), [(1, 1)]);
        let header = [&(sample.len() as u32 + 8).to_be_bytes()[..], b"mdat"].concat();
        for &offset in &expected {
            assert_eq!(out.at(offset - 8), header);
        }

        let mut out = Sparse::default();
        let mut file = StreamingFile::new_seekable(track.brands, track.timescale, &mut out);
        for _ in 0..65 {
            file.push(&sample, 1024).unwrap();
        }
        file.finish(&track, 65 * 1024 - 1024).unwrap();
        let mut header = vec![0, 0, 0, 1, b'm', b'd', b'a', b't'];
        header.extend_from_slice(&(payload + 16).to_be_bytes());
        assert_eq!(out.at(ftyp), header);
        let moov_at = ftyp + 16 + payload;
        let moov = out.at(moov_at);
        assert_eq!(out.len, moov_at + moov.len() as u64);
        assert_eq!(out.at, out.len, "the output is left at the file's end");
        assert_eq!(chunk_offsets(moov), [ftyp + 16]);
        assert_eq!(table(moov, b"stsc"), [1, 1, 65, 1]);
    }

    #[test]
    fn the_room_holds_a_free_box_and_a_compact_header_or_a_large_one() {
        let compact = u64::from(u32::MAX) - 8;
        assert_eq!(
            media_data_header_in_room(compact),
            [&[0, 0, 0, 8][..], b"free", &[0xff; 4], b"mdat"].concat()[..]
        );
        let large = compact + 1;
        assert_eq!(
            media_data_header_in_room(large),
            [&[0, 0, 0, 1][..], b"mdat", &(large + 16).to_be_bytes()].concat()[..]
        );
    }

    /// An output that writes at its end wherever it is sought, as a file
    /// opened for appending does.
    #[derive(Default)]
    struct Appending(io::Cursor<Vec<u8>>);

    impl Write for Appending {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let end = self.0.get_ref().len() as u64;
            self.0.set_position(end);
            self.0.write(bytes)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Seek for Appending {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.0.seek(to)
        }
    }

    #[test]
    fn an_appending_output_is_refused() {
        let track = track(44_100);
        let mut file =
            StreamingFile::new_seekable(track.brands, track.timescale, Appending::default());
        file.push(&[1, 2, 3], 1024).unwrap();
        let error = file.finish(&track, 0).unwrap_err();
        assert!(error.to_string().contains("appending"), "{error}");
        assert!(file.check().is_err());
    }

    /// A seekable output need not be at its start: the file starts where
    /// it is, and its offsets count from there.
    #[test]
    fn a_seekable_file_starts_where_its_output_is() {
        let samples = samples(5);
        let expected = write(true, &samples, 5 * 1024 - 1024);
        let track = track(44_100);
        let mut out = io::Cursor::new(vec![0xee; 40]);
        out.set_position(40);
        let mut file = StreamingFile::new_seekable(track.brands, track.timescale, &mut out);
        for sample in &samples {
            file.push(sample, 1024).unwrap();
        }
        file.finish(&track, 5 * 1024 - 1024).unwrap();
        assert_eq!(out.position(), 40 + expected.len() as u64);
        assert!(out.get_ref()[40..] == expected);
    }
}

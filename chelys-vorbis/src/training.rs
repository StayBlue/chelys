// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The making of the codeword lengths of [`books`](super::books): an
//! ignored test, which writes `books/tables.rs`.
//!
//! It needs the tuning set of chelys's corpus (see
//! `chelys_core::quality`) as raw 32-bit float PCM at 44.1 kHz, the stereo
//! tracks in the directory `s44` and their mixes to mono in `m44`:
//!
//! ```text
//! CHELYS_TUNING_SET=DIR cargo test --release -p chelys-vorbis -- --ignored train
//! ```

use std::cell::RefCell;
use std::cmp::Ordering::{Equal, Greater, Less};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::books::SETS;
use super::codebook::huffman_lengths;
use super::floor;
use super::residue::ResidueKind;
use super::setup::{Mode, Setup};
use super::{Config, Encoder, Packet, Rate, audio};

/// Of the long blocks, and the short ones that take their places, one in
/// this many is sampled.
const SAMPLED: usize = 16;

/// The most times that the books are fitted to the entries coded with the
/// last: they come to rest well before.
const ROUNDS: usize = 30;

/// What each count, a mean of the streams', is raised by, so that an entry
/// never coded in the blocks sampled still has a codeword.
const UNSEEN: f64 = 0.01;

/// The share of the counts of each set of higher offsets that a set's books
/// are fitted to besides its own, so that they suit content unlike the music
/// too: a few steady tones leave most partitions zeros at any offset, as
/// music does at a higher one, and in books fitted to music alone at a low
/// one, such partitions take many bits.
const SHARE_OF_SPARSER: f64 = 0.3;

/// A block coded, as [`audio::packet`] takes it.
struct Block {
    mode: Mode,
    floors: Vec<Option<Vec<u32>>>,
    residues: Vec<Vec<i16>>,
}

#[derive(Default)]
struct Sample {
    blocks: Vec<Block>,
    long: usize,
    short: usize,
}

thread_local! {
    static SAMPLE: RefCell<Option<Sample>> = const { RefCell::new(None) };
}

/// Samples a block that the encoder codes, where this thread trains.
pub(crate) fn sample(mode: Mode, floors: &[Option<Vec<u32>>], residues: &[Vec<i32>]) {
    SAMPLE.with_borrow_mut(|sample| {
        let Some(sample) = sample else { return };
        let hop = match mode {
            Mode::Long => {
                sample.long += 1;
                sample.long + sample.short / 8
            }
            Mode::Short => {
                sample.short += 1;
                sample.long + sample.short.div_ceil(8)
            }
        };
        if hop % SAMPLED == 1 {
            sample.blocks.push(Block {
                mode,
                floors: floors.to_vec(),
                residues: (residues.iter())
                    .map(|residue| residue.iter().map(|&v| v as i16).collect())
                    .collect(),
            });
        }
    });
}

/// The blocks sampled of the track of raw PCM at `path`.
fn blocks(path: &Path, channels: usize, noise_offset_db: f64) -> Vec<Block> {
    let pcm: Vec<f32> = (std::fs::read(path).unwrap().chunks_exact(4))
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let rate = Rate::Variable { noise_offset_db };
    let mut encoder = Encoder::new(Config::new(44_100, channels, rate)).unwrap();
    SAMPLE.set(Some(Sample::default()));
    let mut out = |_: Packet<'_>| {};
    encoder.encode_interleaved(&pcm, &mut out).unwrap();
    encoder.finish(&mut out);
    SAMPLE.take().unwrap().blocks
}

/// `f` of each of `items`, on 8 threads.
fn each<T: Sync, U: Send>(items: &[T], f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                while let Some(item) = items.get(next.fetch_add(1, Relaxed)) {
                    let u = f(item);
                    out.lock().unwrap().push(u);
                }
            });
        }
    });
    out.into_inner().unwrap()
}

/// The lengths of a Huffman code for `counts`, raised by [`UNSEEN`], of the
/// entries that a book codes, and 0 for the others.
fn lengths(counts: &[f64], coded: &[bool]) -> Vec<u8> {
    let weights: Vec<f64> = (counts.iter().zip(coded))
        .filter(|&(_, &coded)| coded)
        .map(|(&count, _)| count + UNSEEN)
        .collect();
    let mut lengths = huffman_lengths(&weights).into_iter();
    (coded.iter())
        .map(|&coded| if coded { lengths.next().unwrap() } else { 0 })
        .collect()
}

/// The lengths of each set's books that its `tracks` train: its streams,
/// each a track's blocks at an offset.
fn train(channels: usize, sets: &[Vec<Vec<Block>>]) -> Vec<Vec<Vec<u8>>> {
    let kind = if channels == 2 {
        ResidueKind::Coupled
    } else {
        ResidueKind::Uncoupled
    };
    let mut coded = kind.entries();
    coded.extend(floor::entries().map(|entries| vec![true; entries]));
    let fit = |counts: &[Vec<f64>]| -> Vec<Vec<u8>> {
        (counts.iter().zip(&coded))
            .map(|(counts, coded)| lengths(counts, coded))
            .collect()
    };
    let none: Vec<Vec<f64>> = coded.iter().map(|coded| vec![0.0; coded.len()]).collect();
    // From equal lengths, with which a partition takes the class of the
    // least reach.
    let mut books = vec![fit(&none); sets.len()];
    for round in 0..ROUNDS {
        let counts: Vec<_> = (sets.iter().zip(&books))
            .map(|(tracks, books)| count(channels, tracks, books))
            .collect();
        let fitted: Vec<_> = (0..sets.len())
            .map(|set| {
                let mut mixed = none.clone();
                for (other, counts) in counts.iter().enumerate() {
                    let share = match other.cmp(&set) {
                        Less => 0.0,
                        Equal => 1.0,
                        Greater => SHARE_OF_SPARSER,
                    };
                    for (mixed, counts) in mixed.iter_mut().zip(counts) {
                        for (mixed, count) in mixed.iter_mut().zip(counts) {
                            *mixed += share * count;
                        }
                    }
                }
                fit(&mixed)
            })
            .collect();
        println!("round {round}");
        if fitted == books {
            break;
        }
        books = fitted;
    }
    books
}

/// How often a stream of `tracks` codes each entry of each of its books, of
/// lengths `books`, on average.
fn count(channels: usize, tracks: &[Vec<Block>], books: &[Vec<u8>]) -> Vec<Vec<f64>> {
    let each = each(tracks, |track| {
        let setup = Setup::with_lengths(channels, books);
        for block in track {
            let floors: Vec<_> = block.floors.iter().map(Option::as_deref).collect();
            let residues: Vec<Vec<i32>> = (block.residues.iter())
                .map(|residue| residue.iter().map(|&v| v.into()).collect())
                .collect();
            let residues: Vec<_> = residues.iter().map(Vec::as_slice).collect();
            audio::packet(&setup, block.mode, true, true, &floors, &residues);
        }
        setup.uses()
    });
    (books.iter().enumerate())
        .map(|(book, lengths)| {
            (0..lengths.len())
                .map(|entry| {
                    let uses = each.iter().map(|uses| {
                        // A floor's books have unused entries before those
                        // they code, for the values that other books do.
                        let uses = &uses[book];
                        uses[uses.len() - lengths.len() + entry]
                    });
                    uses.sum::<u64>() as f64 / tracks.len() as f64
                })
                .collect()
        })
        .collect()
}

#[test]
// disabled-check: not a check, but the tool that writes `books/tables.rs`.
#[ignore = "writes the tables, from the tuning set"]
fn train_the_books() {
    let dir = PathBuf::from(std::env::var("CHELYS_TUNING_SET").expect("the tuning set"));
    let mut out = String::from(
        "// Copyright (c) 2026 StayBlue\n// SPDX-License-Identifier: MIT\n\n\
         // Written by `training`: not to be edited.\n\n\
         use super::{Lengths, SETS};\n",
    );
    for (channels, name, tracks) in [(1, "UNCOUPLED", "m44"), (2, "COUPLED", "s44")] {
        let mut paths: Vec<PathBuf> = (std::fs::read_dir(dir.join(tracks)).unwrap())
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        let sets: Vec<Vec<Vec<Block>>> = (SETS.iter())
            .map(|set| {
                let streams: Vec<(&PathBuf, f64)> = (paths.iter())
                    .flat_map(|path| set.offsets_db.iter().map(move |&offset| (path, offset)))
                    .collect();
                each(&streams, |&(path, offset)| blocks(path, channels, offset))
            })
            .collect();
        writeln!(out, "\npub const {name}: [Lengths; SETS.len()] = [").unwrap();
        for books in train(channels, &sets) {
            writeln!(out, "    &[").unwrap();
            for book in books {
                let lengths: Vec<String> = book.iter().map(u8::to_string).collect();
                let lines: Vec<String> = lengths.chunks(40).map(|l| l.join(",")).collect();
                writeln!(out, "        &[{}],", lines.join(",\n          ")).unwrap();
            }
            writeln!(out, "    ],").unwrap();
        }
        writeln!(out, "];").unwrap();
    }
    std::fs::write(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/books/tables.rs"),
        out,
    )
    .unwrap();
}

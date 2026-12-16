// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The residue (clause 8): the spectrum divided by the floor, as integers,
//! in partitions of lines that each take the books of their class, in up
//! to three passes.
//!
//! The specification defines only the decoding; the residue's type,
//! partitions, classes and books here are chelys's own. Where channels are
//! coded each on its own, it is of type 1 (clause 8.4): each channel's
//! vector coded on its own, its scalars in order. Where a stereo stream
//! couples them, as a magnitude and an angle, it is of type 2 (clause
//! 8.5): their vectors interleaved, and coded as one, so that each
//! partition holds the magnitude and angle of the same lines and the books
//! code them together.
//!
//! A stereo pair's partition without angles, as those of channels alike or
//! of a silent one are, has classes of its own, whose books code its
//! magnitudes alone. Each partition takes the class that codes it in the
//! fewest bits, rather than the first that reaches its values. Together,
//! and with the books fitted to the rate (see [`books`](super::books)), 20
//! s of each of 6 tracks took 5 to 10% fewer bytes at levels 0 to 100,
//! mixed to mono but coded in stereo, or with the right channel silent,
//! than with 6 classes and one set of books; as they were, in stereo, the
//! tuning set took 2 to 6% fewer.
//!
//! Type 2 is the smaller: on the 51 tracks of the tuning set of chelys's
//! corpus at 44.1 kHz in stereo, at a noise offset of 3 dB, coupled
//! without narrowing the angles and each with one set of books counted
//! for it, the streams took 132.1 kbit/s of type 2 and 155.4 of
//! type 1; coded each on its own, 132.0 of type 2 and 138.3 of type 1.

use super::bitpack::BitPacker;
use super::books::used;
use super::codebook::{Codebook, Lattice};
use super::setup::BLOCKSIZES;

/// `residue_partition_size`.
pub const PARTITION_SIZE: usize = 16;

/// The largest magnitude a residue value may have: the largest that the
/// passes of the last class reach.
pub const MAX_VALUE: i32 = 15 * 289 + 8 * 17 + 8;

/// A value book: a lattice of integers coded as vectors of its dimension.
struct ValueBook {
    dimensions: u16,
    lattice: Lattice,
    /// Whether it codes only vectors whose every second scalar, an angle
    /// where the stereo pair is coupled, is 0, its other entries unused.
    #[cfg_attr(not(test), allow(dead_code))]
    magnitudes_only: bool,
}

/// The value books. Where no channels are coupled, the residue takes the
/// [`UNCOUPLED_BOOKS`] first.
const VALUE_BOOKS: [ValueBook; 12] = [
    value_book(4, 1, 1),
    value_book(2, 2, 1),
    value_book(2, 4, 1),
    value_book(2, 8, 1),
    value_book(4, 1, 17),
    value_book(1, 15, 17),
    value_book(1, 15, 289),
    magnitude_book(4, 1, 1),
    magnitude_book(4, 2, 1),
    magnitude_book(2, 4, 1),
    magnitude_book(2, 8, 1),
    magnitude_book(4, 1, 17),
];

const UNCOUPLED_BOOKS: usize = 7;

/// The book of the integers from `-reach` to `reach` times `delta`.
const fn value_book(dimensions: u16, reach: i32, delta: u32) -> ValueBook {
    ValueBook {
        dimensions,
        lattice: Lattice {
            minimum: -reach * delta as i32,
            delta,
            values: 2 * reach as u32 + 1,
        },
        magnitudes_only: false,
    }
}

/// The book of the integers from `-reach` to `reach` times `delta` as
/// magnitudes, of angles of 0.
const fn magnitude_book(dimensions: u16, reach: i32, delta: u32) -> ValueBook {
    ValueBook {
        magnitudes_only: true,
        ..value_book(dimensions, reach, delta)
    }
}

/// The classes, by the largest magnitude of a partition's values that each
/// codes, and the value books of its passes, as indices into
/// [`VALUE_BOOKS`]. Where no channels are coupled, the residue takes the
/// [`UNCOUPLED_CLASSES`] first. A partition takes the class that codes it
/// in the fewest bits (see [`Residue::code`]).
///
/// Each pass but the last codes the values rounded to the delta of its
/// book; the last, of delta 1, codes what is left. Class 0 codes a
/// partition of zeros, in no pass.
///
/// The last five code partitions whose angles are all 0: those of
/// channels alike, or made so (see [`coupling`](super::coupling)), and of
/// a channel coupled with one that is silent.
const CLASSES: [(i32, &[usize]); 13] = [
    (0, &[]),
    (1, &[0]),
    (2, &[1]),
    (4, &[2]),
    (8, &[3]),
    (17 + 8, &[4, 3]),
    (15 * 17 + 8, &[5, 3]),
    (MAX_VALUE, &[6, 5, 3]),
    (1, &[7]),
    (2, &[8]),
    (4, &[9]),
    (8, &[10]),
    (17 + 8, &[11, 10]),
];

const UNCOUPLED_CLASSES: usize = 8;

/// The most passes of any class.
const PASSES: usize = 3;

/// How many times as far as a partition's largest magnitude a class may
/// reach and still be tried for it: a book that reaches further codes small
/// values in more bits, but a pair of partitions alike may save more on
/// their classifications.
const EXCESS_REACH: i32 = 2;

/// The classifications coded by each codeword of the classification book:
/// its dimension.
const CLASSWORDS_PER_CODEWORD: usize = 2;

/// What a residue codes: each channel's vector on its own, or the
/// magnitude and angle of a coupled stereo pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidueKind {
    Uncoupled,
    Coupled,
}

impl ResidueKind {
    fn classes(self) -> &'static [(i32, &'static [usize])] {
        match self {
            ResidueKind::Uncoupled => &CLASSES[..UNCOUPLED_CLASSES],
            ResidueKind::Coupled => &CLASSES,
        }
    }

    fn value_books(self) -> &'static [ValueBook] {
        match self {
            ResidueKind::Uncoupled => &VALUE_BOOKS[..UNCOUPLED_BOOKS],
            ResidueKind::Coupled => &VALUE_BOOKS,
        }
    }

    /// For each of the residue's books, the classification book and then
    /// the value books, whether it codes each of its entries.
    #[cfg(test)]
    pub fn entries(self) -> Vec<Vec<bool>> {
        let mut books = vec![vec![true; self.classes().len().pow(2)]];
        books.extend(self.value_books().iter().map(|book| {
            let values = book.lattice.values as usize;
            (0..values.pow(u32::from(book.dimensions)))
                .map(|entry| {
                    let digit = |i| entry / values.pow(i) % values;
                    !book.magnitudes_only
                        || (1..u32::from(book.dimensions))
                            .step_by(2)
                            .all(|i| digit(i) == values / 2)
                })
                .collect()
        }));
        books
    }
}

/// A residue's configuration and books.
///
/// The setup header has one residue for each block size, which spans every
/// line of the block, from `residue_begin`, 0, to `residue_end`; both take
/// the same books, which the setup header writes once. A decoder would
/// limit a long block's residue to a short block's lines (clause 8.6.2),
/// but a residue of its own for short blocks spares a decoder the limit.
#[derive(Clone, Debug)]
pub struct Residue {
    kind: ResidueKind,
    /// `residue_end`: the lines of the block, of each of the two channels
    /// interleaved where coupled (clause 8.6.1).
    end: usize,
    /// The number of the classification book among the setup header's
    /// codebooks; the value books follow it.
    first_book: u8,
    classbook: Codebook,
    value_books: Vec<Codebook>,
}

impl Residue {
    /// The number of books of a residue of `kind`.
    pub fn books(kind: ResidueKind) -> usize {
        1 + kind.value_books().len()
    }

    /// The residue of `kind` of the blocks of `blockflag`, whose books are
    /// numbered from `first_book` among the setup header's codebooks, in
    /// the order of [`codebooks`](Self::codebooks), in which `lengths`
    /// gives their codeword lengths (see [`books`](super::books)).
    pub fn new(
        blockflag: bool,
        kind: ResidueKind,
        first_book: u8,
        lengths: &[impl AsRef<[u8]>],
    ) -> Self {
        let (classes, values) = lengths.split_first().expect("a classification book");
        let classbook = Codebook::new(CLASSWORDS_PER_CODEWORD as u16, used(classes.as_ref()));
        let value_books = (kind.value_books().iter().zip(values))
            .map(|(book, lengths)| {
                Codebook::with_lattice(book.dimensions, used(lengths.as_ref()), book.lattice)
            })
            .collect();
        let lines = BLOCKSIZES[usize::from(blockflag)] / 2;
        Self {
            kind,
            end: match kind {
                ResidueKind::Uncoupled => lines,
                ResidueKind::Coupled => 2 * lines,
            },
            first_book,
            classbook,
            value_books,
        }
    }

    /// The residue's type: 1 uncoupled, 2 coupled.
    pub fn residue_type(&self) -> u32 {
        match self.kind {
            ResidueKind::Uncoupled => 1,
            ResidueKind::Coupled => 2,
        }
    }

    /// The residue's codebooks, the classification book and then the value
    /// books, in order.
    pub fn codebooks(&self) -> Vec<Codebook> {
        let mut books = vec![self.classbook.clone()];
        books.extend(self.value_books.iter().cloned());
        books
    }

    /// Writes the residue's configuration (clause 8.6.1), after its type.
    pub fn write_setup(&self, out: &mut BitPacker) {
        out.write(0, 24); // residue_begin
        out.write(self.end as u32, 24);
        out.write(PARTITION_SIZE as u32 - 1, 24);
        let classes = self.kind.classes();
        out.write(classes.len() as u32 - 1, 6);
        out.write(u32::from(self.first_book), 8); // residue_classbook
        for (_, passes) in classes {
            // residue_cascade: a bit for each pass, all in low_bits.
            out.write((1 << passes.len()) - 1, 3);
            out.write_bool(false);
        }
        for (_, passes) in classes {
            for &book in *passes {
                out.write(u32::from(self.first_book) + 1 + book as u32, 8);
            }
        }
    }

    /// Writes the residue of a packet whose vectors, each of `lines` lines,
    /// are `vectors`, in their channels' order: `None` for a vector marked
    /// "do not decode" (clause 8.6.2).
    ///
    /// # Panics
    ///
    /// If a vector is not of `lines` lines, or a value is beyond
    /// [`MAX_VALUE`].
    pub fn write(&self, vectors: &[Option<&[i32]>], lines: usize, out: &mut BitPacker) {
        for vector in vectors.iter().flatten() {
            assert_eq!(vector.len(), lines, "a vector of the block's lines");
        }
        match self.kind {
            ResidueKind::Uncoupled => {
                let coded: Vec<&[i32]> = vectors.iter().flatten().copied().collect();
                self.write_type_1(&coded, lines, out);
            }
            // Type 2 decodes every vector, interleaved, unless none is to
            // be decoded, when it reads nothing (clause 8.6.5).
            ResidueKind::Coupled if vectors.iter().any(Option::is_some) => {
                let channels = vectors.len();
                let mut interleaved = vec![0; channels * lines];
                for (c, vector) in vectors.iter().enumerate() {
                    for (i, &value) in vector.unwrap_or(&[]).iter().enumerate() {
                        interleaved[i * channels + c] = value;
                    }
                }
                self.write_type_1(&[&interleaved], channels * lines, out);
            }
            ResidueKind::Coupled => {}
        }
    }

    /// Writes `vectors`, each of `len` values, as residue type 1 does
    /// (clause 8.6.4).
    fn write_type_1(&self, vectors: &[&[i32]], len: usize, out: &mut BitPacker) {
        let partitions = self.end.min(len) / PARTITION_SIZE;
        let classes = self.kind.classes();
        let coded: Vec<Vec<Coded>> = vectors
            .iter()
            .map(|vector| {
                assert_eq!(vector.len(), len, "a vector of the residue's length");
                self.code(&vector[..partitions * PARTITION_SIZE])
            })
            .collect();
        for pass in 0..PASSES {
            for partition in 0..partitions {
                if pass == 0 && partition % CLASSWORDS_PER_CODEWORD == 0 {
                    for coded in &coded {
                        // The first classification the most significant
                        // digit; those past the last partition, 0.
                        let entry = (0..CLASSWORDS_PER_CODEWORD).fold(0, |entry, i| {
                            let class = coded.get(partition + i).map_or(0, |coded| coded.class);
                            entry * classes.len() + class
                        });
                        self.classbook.write_entry(out, entry);
                    }
                }
                for coded in &coded {
                    let coded = &coded[partition];
                    let passes = classes[coded.class].1;
                    let Some(&book) = passes.get(pass) else {
                        continue;
                    };
                    let book = &self.value_books[book];
                    let before: usize = (passes[..pass].iter())
                        .map(|&book| PARTITION_SIZE / self.value_books[book].dimensions())
                        .sum();
                    for &entry in &coded.entries[before..][..PARTITION_SIZE / book.dimensions()] {
                        book.write_entry(out, usize::from(entry));
                    }
                }
            }
        }
    }

    /// Each partition of `vector` as the class that it takes codes it: of
    /// the partitions that a codeword of the classification book codes, the
    /// classes that take the fewest bits, that codeword's and the value
    /// books' together; of those that tie, the first.
    fn code(&self, vector: &[i32]) -> Vec<Coded> {
        let classes = self.kind.classes().len();
        let mut out = Vec::with_capacity(vector.len() / PARTITION_SIZE);
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for pair in vector.chunks(CLASSWORDS_PER_CODEWORD * PARTITION_SIZE) {
            let (values, after) = pair.split_at(PARTITION_SIZE);
            self.candidates(values, &mut first);
            if after.is_empty() {
                second.clear();
                second.push(Coded::ZEROS);
            } else {
                self.candidates(after, &mut second);
            }
            let mut best = (u32::MAX, 0, 0);
            for (i, a) in first.iter().enumerate() {
                for (j, b) in second.iter().enumerate() {
                    let codeword = self.classbook.length(a.class * classes + b.class);
                    let bits = a.bits + b.bits + u32::from(codeword.expect("a used entry"));
                    best = best.min((bits, i, j));
                }
            }
            out.push(first[best.1]);
            if !after.is_empty() {
                out.push(second[best.2]);
            }
        }
        out
    }

    /// Gives `out` the partition `values` as each class that may take it
    /// codes it: class 0 alone where it is all zeros; and else those that
    /// reach its largest magnitude, but for those that reach over
    /// [`EXCESS_REACH`] times as far, unless none else does. Where a stereo
    /// pair's angles are all 0, they are those for that alone, if they
    /// reach.
    fn candidates(&self, values: &[i32], out: &mut Vec<Coded>) {
        out.clear();
        let largest = values.iter().fold(0, |largest, v| v.abs().max(largest));
        if largest == 0 {
            out.push(Coded::ZEROS);
            return;
        }
        let without_angles = self.kind == ResidueKind::Coupled
            && largest <= CLASSES[CLASSES.len() - 1].0
            && values.iter().skip(1).step_by(2).all(|&angle| angle == 0);
        let mut classes = if without_angles {
            UNCOUPLED_CLASSES..CLASSES.len()
        } else {
            1..UNCOUPLED_CLASSES
        };
        let least = classes
            .find(|&class| CLASSES[class].0 >= largest)
            .unwrap_or_else(|| panic!("a residue value of {largest}"));
        out.push(self.coded(values, least));
        out.extend(
            classes
                .take_while(|&class| CLASSES[class].0 <= EXCESS_REACH * largest)
                .map(|class| self.coded(values, class)),
        );
    }

    /// The partition `values` as `class` codes it.
    fn coded(&self, values: &[i32], class: usize) -> Coded {
        let mut coded = Coded {
            class,
            ..Coded::ZEROS
        };
        let mut left = [0; PARTITION_SIZE];
        left.copy_from_slice(values);
        let mut at = 0;
        for &book in CLASSES[class].1 {
            let lattice = VALUE_BOOKS[book].lattice;
            let indices = take_pass(&mut left, lattice);
            let book = &self.value_books[book];
            let entries = &mut coded.entries[at..][..PARTITION_SIZE / book.dimensions()];
            match book.dimensions() {
                1 => entries_of::<1>(&indices, lattice, entries),
                2 => entries_of::<2>(&indices, lattice, entries),
                _ => entries_of::<4>(&indices, lattice, entries),
            }
            for &mut entry in &mut *entries {
                let length = book.length(usize::from(entry)).expect("a used entry");
                coded.bits += u32::from(length);
            }
            at += entries.len();
        }
        coded
    }
}

/// The entries of the vectors of `D` scalars of `lattice` that `indices`
/// are in, the first scalar the least significant digit (clause 3.2.1,
/// "Vector value decode: Lookup type 1").
fn entries_of<const D: usize>(
    indices: &[u32; PARTITION_SIZE],
    lattice: Lattice,
    entries: &mut [u16],
) {
    for (vector, entry) in indices.chunks_exact(D).zip(entries) {
        *entry = (vector.iter().rev()).fold(0, |entry, &i| entry * lattice.values + i) as u16;
    }
}

/// A partition as a class codes it.
#[derive(Clone, Copy)]
struct Coded {
    class: usize,
    /// The bits that its passes take.
    bits: u32,
    /// The entries of its passes' books, pass by pass, and then unused
    /// ones.
    entries: [u16; PASSES * PARTITION_SIZE],
}

impl Coded {
    /// A partition of zeros, as class 0 codes it, in no pass.
    const ZEROS: Self = Self {
        class: 0,
        bits: 0,
        entries: [0; PASSES * PARTITION_SIZE],
    };
}

/// What a pass of a book of `lattice` codes of each value of a partition of
/// which the passes before it left `left`, as indices among the lattice's
/// values; and leaves there what is left after it.
fn take_pass(left: &mut [i32; PARTITION_SIZE], lattice: Lattice) -> [u32; PARTITION_SIZE] {
    let reach = (lattice.values / 2) as i32;
    if lattice.delta == 1 {
        // A last pass, which takes all that is left.
        return std::mem::take(left).map(|value| (value + reach) as u32);
    }
    // How many of `delta` a value is nearest. The deltas are odd, so none
    // is halfway.
    let delta = lattice.delta as i32;
    let nearest = left.map(|value| (value + value.signum() * (delta / 2)) / delta);
    for (value, nearest) in left.iter_mut().zip(nearest) {
        *value -= nearest * delta;
    }
    nearest.map(|nearest| (nearest + reach) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::books;

    fn residue(kind: ResidueKind) -> Residue {
        let channels = if kind == ResidueKind::Coupled { 2 } else { 1 };
        Residue::new(true, kind, 0, books::lengths(channels, 0.0))
    }

    #[test]
    fn each_class_reaches_its_limit_with_its_passes() {
        for (class, &(limit, passes)) in CLASSES.iter().enumerate().skip(1) {
            let reach: i32 = passes
                .iter()
                .map(|&book| {
                    let lattice = VALUE_BOOKS[book].lattice;
                    lattice.scalar(lattice.values - 1)
                })
                .sum();
            assert!(reach >= limit, "class {class}");
            assert_eq!(VALUE_BOOKS[*passes.last().unwrap()].lattice.delta, 1);
        }
    }

    #[test]
    fn the_passes_add_up_to_the_values() {
        let values: Vec<i32> = (-MAX_VALUE..=MAX_VALUE).collect();
        for values in values.chunks_exact(PARTITION_SIZE) {
            let largest = values.iter().map(|v| v.abs()).max().unwrap();
            for (limit, passes) in CLASSES {
                if limit < largest {
                    continue;
                }
                let mut sums = [0; PARTITION_SIZE];
                let mut left = [0; PARTITION_SIZE];
                left.copy_from_slice(values);
                for &book in passes {
                    let lattice = VALUE_BOOKS[book].lattice;
                    for (sum, index) in sums.iter_mut().zip(take_pass(&mut left, lattice)) {
                        assert!(index < lattice.values);
                        *sum += lattice.scalar(index);
                    }
                }
                assert_eq!(sums, values);
            }
        }
    }

    #[test]
    fn partitions_take_classes_that_code_them() {
        let mut values = vec![0; 6 * PARTITION_SIZE];
        values[PARTITION_SIZE + 1] = -1;
        values[2 * PARTITION_SIZE + 3] = 9;
        values[3 * PARTITION_SIZE] = -264;
        for even in values[4 * PARTITION_SIZE..].iter_mut().step_by(2) {
            *even = 1;
        }
        for kind in [ResidueKind::Uncoupled, ResidueKind::Coupled] {
            let coded = residue(kind).code(&values);
            let classes: Vec<usize> = coded.iter().map(|coded| coded.class).collect();
            assert_eq!(classes[0], 0);
            let limits: Vec<i32> = classes.iter().map(|&c| kind.classes()[c].0).collect();
            assert!((1..=4).contains(&limits[1]), "{limits:?}");
            assert!(limits[2] >= 9 && limits[3] >= 264, "{limits:?}");
            // Two partitions of magnitudes without angles.
            let without_angles = classes[4..].iter().all(|&c| c >= UNCOUPLED_CLASSES);
            assert_eq!(without_angles, kind == ResidueKind::Coupled);
        }
    }

    /// With the books of each set, a pair of partitions is written in as few
    /// bits as any pair of its candidates takes.
    #[test]
    fn a_pair_of_partitions_is_written_in_the_fewest_bits() {
        let pairs: Vec<[i32; 2 * PARTITION_SIZE]> = (1..=30)
            .flat_map(|reach: i32| {
                // Of each reach, without angles and with them, first few
                // values that are not 0 and then many.
                [(2, 7), (2, 1), (1, 7), (1, 1)].map(|(step, every)| {
                    std::array::from_fn(|i| {
                        let i = i as i32;
                        let coded = i % step == 0 && i / step % every == 0;
                        i32::from(coded) * (i * i * 7 % (2 * reach + 1) - reach)
                    })
                })
            })
            .collect();
        for (kind, channels) in [(ResidueKind::Uncoupled, 1), (ResidueKind::Coupled, 2)] {
            for set in &books::SETS {
                let lengths = books::lengths(channels, set.offsets_db[0]);
                let residue = Residue::new(true, kind, 0, lengths);
                for pair in &pairs {
                    let mut out = BitPacker::new();
                    residue.write_type_1(&[pair], pair.len(), &mut out);

                    let [mut first, mut second] = [Vec::new(), Vec::new()];
                    residue.candidates(&pair[..PARTITION_SIZE], &mut first);
                    residue.candidates(&pair[PARTITION_SIZE..], &mut second);
                    let fewest = (first.iter())
                        .flat_map(|a| second.iter().map(move |b| [a, b]))
                        .map(|[a, b]| {
                            let entry = a.class * kind.classes().len() + b.class;
                            let codeword = residue.classbook.length(entry).unwrap();
                            let values = [a, b].map(|coded| written_bits(&residue, coded));
                            usize::from(codeword) + values[0] + values[1]
                        })
                        .min();
                    assert_eq!(Some(out.bit_len()), fewest, "{pair:?}");
                }
            }
        }
    }

    /// The bits that the passes of `coded` take, as its books write them.
    fn written_bits(residue: &Residue, coded: &Coded) -> usize {
        let mut out = BitPacker::new();
        let mut entries = coded.entries.iter();
        for &book in CLASSES[coded.class].1 {
            let book = &residue.value_books[book];
            for &entry in entries.by_ref().take(PARTITION_SIZE / book.dimensions()) {
                book.write_entry(&mut out, usize::from(entry));
            }
        }
        out.bit_len()
    }

    #[test]
    fn the_classification_book_has_an_entry_for_each_pair() {
        let residue = residue(ResidueKind::Coupled);
        assert_eq!(residue.classbook.entries(), CLASSES.len().pow(2));
        assert_eq!(residue.classbook.dimensions(), CLASSWORDS_PER_CODEWORD);
        for book in &residue.value_books {
            assert_eq!(PARTITION_SIZE % book.dimensions(), 0);
        }
    }
}

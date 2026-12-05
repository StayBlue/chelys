// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! A frame of coded elements and the data streams it carries, as long as
//! the bit reservoir allows, framed as the stream asks.

use chelys_core::__private::bitstream::BitWriter;

use super::{FRAME_SAMPLES, FrameSink, StreamConfig};
use crate::adts;
use crate::rate::{self, Control, MeanSteering};
use crate::raw_data_block;
use crate::raw_data_block::element::CodedElement;
use crate::raw_data_block::fill::SbrFill;
use crate::reservoir::BitReservoir;

/// What bounds the length of each frame of a stream.
#[derive(Clone, Debug)]
pub enum FrameRate {
    /// At a constant rate, the bit reservoir.
    Constant(BitReservoir),
    /// At a variable or mean rate, the longest frame alone (see
    /// [`StreamConfig::max_variable_frame_len`]); at a mean rate, the
    /// offset is steered.
    Variable {
        max_frame_len: usize,
        noise_offset_db: f64,
        steering: Option<MeanSteering>,
        /// How far the offset is lowered before it raises the allowance:
        /// [`rate::PRINTED_QUIET_SHIFT_DB`], by the share of the way the
        /// stream's reading of the threshold in quiet is toward the
        /// threshold as printed.
        shift_db: f64,
        /// The fewest bits a frame is given (see [`Self::least_bits`]).
        least_bits: u32,
    },
}

/// `adts_buffer_fullness` of a stream of variable rate, in which "buffer
/// fullness is not applicable" (clause 8.1.3.2.2).
pub const VARIABLE_RATE_FULLNESS: u32 = 0x7FF;

impl FrameRate {
    /// The frames' bounds of a stream of `config`, if every frame of it
    /// can be written.
    pub fn new(config: &StreamConfig) -> Option<Self> {
        let reservoir = config.reservoir()?;
        let max_frame_len = config.max_variable_frame_len();
        let mean_bits = u64::from(config.bits_per_second) * FRAME_SAMPLES as u64
            / u64::from(config.sampling_frequency.hz());
        let least_bits = (mean_bits as f64 * rate::LEAST_BITS_OF_THE_MEAN) as u32;
        let shift_db = rate::PRINTED_QUIET_SHIFT_DB * config.quiet_threshold().printed_share();
        Some(match config.control {
            Control::Constant => Self::Constant(reservoir),
            Control::Variable { noise_offset_db } => Self::Variable {
                max_frame_len,
                noise_offset_db,
                steering: None,
                shift_db,
                least_bits,
            },
            Control::Mean => Self::Variable {
                max_frame_len,
                noise_offset_db: 0.0,
                shift_db,
                least_bits,
                steering: Some(rate::mean_steering(
                    config.bits_per_second,
                    config.sampling_frequency.hz(),
                    config.bits_per_sample(),
                )),
            },
        })
    }

    /// The factor by which the next frame's allowed distortion is raised:
    /// 1 at a constant rate.
    pub fn noise_factor(&self) -> f64 {
        match self {
            Self::Constant(_) => 1.0,
            Self::Variable {
                noise_offset_db,
                steering,
                shift_db,
                ..
            } => {
                let offset =
                    (steering.as_ref()).map_or(*noise_offset_db, MeanSteering::noise_offset_db);
                rate::noise_factor(offset - shift_db)
            }
        }
    }

    /// At a variable or mean rate, the fewest bits a frame is given, its
    /// header among them: where its channels within their allowance take
    /// fewer, they are fitted to these by the iteration loops, as at a
    /// constant rate (see [`rate::LEAST_BITS_OF_THE_MEAN`]). `None` at a
    /// constant rate, where the bit reservoir sets them.
    pub fn least_bits(&self) -> Option<u32> {
        match self {
            Self::Constant(_) => None,
            Self::Variable { least_bits, .. } => Some(*least_bits),
        }
    }

    /// The bits the next frame is taken to be given, whatever it needs, in
    /// deciding whether it can be coded in eight short windows: at a
    /// constant rate, the mean or what the reservoir offers (see
    /// [`BitReservoir::offered_bits`]). A frame steered to fewer than the
    /// mean is still given the bits it can be coded in and half of the rest
    /// of a mean frame, where a mean frame holds more (see
    /// [`elements_bits`]).
    pub fn most_bits(&self) -> u32 {
        match self {
            Self::Constant(reservoir) => reservoir.available_bits(0).max(reservoir.offered_bits()),
            Self::Variable { max_frame_len, .. } => 8 * *max_frame_len as u32,
        }
    }
}

/// What an element, or all of the frame's, asks of the frame: the
/// `bit_allocation` of its channels (clause C.1.4, step 15), the bits it
/// takes besides their noiseless coding, the bits their lines take within
/// their allowance, and the fewest bits it can be coded in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Demand {
    pub bit_allocation: f64,
    /// The element's fields, and each channel's `global_gain`, `ics_info()`
    /// and flags.
    pub side_info_bits: u32,
    /// The bits that the lines of the channels coded with lines take with
    /// each band at a step within its allowance whose next coarser step is
    /// not (see
    /// [`ElementEncoder::allowance_bits`](super::element::ElementEncoder::allowance_bits)).
    pub allowance_bits: u32,
    /// See [`ElementEncoder::least_bits`](super::element::ElementEncoder::least_bits).
    pub least_bits: u32,
    /// Whether the block of the frame reaches the end of the input.
    pub ending: bool,
}

impl std::iter::Sum for Demand {
    fn sum<I: Iterator<Item = Self>>(demands: I) -> Self {
        demands.fold(
            Self {
                bit_allocation: 0.0,
                side_info_bits: 0,
                allowance_bits: 0,
                least_bits: 0,
                ending: false,
            },
            |sum, demand| Self {
                bit_allocation: sum.bit_allocation + demand.bit_allocation,
                side_info_bits: sum.side_info_bits + demand.side_info_bits,
                allowance_bits: sum.allowance_bits + demand.allowance_bits,
                least_bits: sum.least_bits + demand.least_bits,
                ending: sum.ending || demand.ending,
            },
        )
    }
}

/// The bits of the frame besides its elements, where it carries
/// `data_bits` of data stream elements: its header, the elements'
/// `id_syn_ele`s, the data stream elements, and `ID_END`.
pub fn frame_overhead_bits(config: &StreamConfig, data_bits: u32) -> u32 {
    let raw_data_block = raw_data_block::overhead_bits(config.channel_configuration);
    8 * config.header_len() as u32 + raw_data_block + data_bits
}

/// `more_bits = bit_allocation - (mean_bits - side_info_bits)` (clause
/// C.1.4, step 15): the bits the frame asks for beyond the mean, which
/// the bit reservoir gives or takes (clause C.7.3).
///
/// Spec gap: step 15 gives `bit_allocation` for a block, which the model
/// computes for each channel, and `more_bits` for the frame, whose bits the
/// reservoir controls; it does not say how the channels' allocations make
/// the frame's. They are summed over the frame's elements, each within the
/// limit of 3000 of its own, as each channel's loop codes its own lines
/// (clause C.7.1).
///
/// Spec gap: Annex C does not define `side_info_bits`. They are taken as
/// the bits of the frame that its channels' noiseless coding does not
/// take, which the perceptual entropy does not count: the header, the
/// `raw_data_block()`'s elements, data stream elements and end, and each
/// channel's `global_gain`, `ics_info()` and flags. `mean_bits` is that of
/// the stream as written,
/// headers and all (see [`BitReservoir::new`]), rounded to a whole bit with
/// `more_bits`.
///
/// Spec reading: this deliberately departs from clause C.7.3 where
/// `more_bits` is negative, which is taken as 0. The perceptual entropy as
/// printed is negative in most frames of music, and far below 0 for
/// silence (-9535 at 44.1 kHz) and steady tones (about -8980 for one of
/// 1 kHz at half of full scale), so that `bit_allocation` is 0 (see
/// [`Analysis::bit_allocation`](crate::psychoacoustic::Analysis::bit_allocation));
/// where it is not, it is a few hundred bits. `more_bits` is then about
/// `side_info_bits - mean_bits`, and clause C.7.3 would give such a frame
/// only its side information whenever the reservoir has room: the first
/// three frames of a stream at 128 kbit/s in stereo, more at lower rates,
/// and a frame in which audio sets in after the reservoir has given bits
/// away, would be coded without lines, and lose their audio. Taken as 0, a
/// frame asks for no more than its need steers it to (see
/// [`elements_bits`]).
pub fn more_bits(config: &StreamConfig, demand: &Demand, data_bits: u32) -> i64 {
    let mean_bits = mean_bits(config);
    let side_info_bits = f64::from(frame_overhead_bits(config, data_bits) + demand.side_info_bits);
    ((demand.bit_allocation - (mean_bits - side_info_bits)).round() as i64).max(0)
}

/// The bits that the frame's elements may take in the next frame, which
/// carries `data_bits` of data stream elements, less its header, the
/// elements' `id_syn_ele`s, the data stream elements and `ID_END`: at a
/// constant rate, those the reservoir makes available to the frame (clause
/// C.7.3) for the bits beyond the mean that [`steered_more_bits`] asks for
/// it by its need, or where step 15's `more_bits` asks for any (see
/// [`more_bits`]), for those and any more that steering asks for. Where a
/// mean frame holds more bits than the frame can be coded in, steering asks
/// for no fewer than those and half of the rest of a mean frame; where it
/// holds fewer, as where the side information and data streams take all of
/// it, the frame asks for the mean, and for more only as step 15's
/// `more_bits` or the reservoir's pull ask, and is coded without the lines
/// that do not fit (see `ElementEncoder::quantize`). At a variable or mean
/// rate, those of the longest frame, of which the elements take what their
/// noise within its allowance takes (see
/// [`ChannelCoding::within_allowance`]).
///
/// Spec reading: this deliberately departs from clause C.1.4, step 15,
/// whose `more_bits` the perceptual entropy gives (see [`more_bits`]). That
/// is 0 in nearly every frame of music, so that each frame would be given
/// the mean, and the reservoir lend only where it is not: at 128 kbit/s in
/// stereo, the lengths of the frames of a track varied by a standard
/// deviation of 21 to 89 bits of 2972, and on the tuning set below, adding
/// it to the bits steered by need changed no frame. A frame's need is taken
/// as the bits of its side information and of its channels' lines with each
/// band at a step within its allowance whose next coarser step is not (see
/// [`Demand::allowance_bits`]), and a frame asks, besides step 15's
/// `more_bits`, for more than the mean where it needs more than the frames
/// before it have, and for less where it needs less (see
/// [`steered_more_bits`]).
///
/// Spec gap: Annex C does not say what becomes of the bits the loops leave
/// in a frame (figure C.6), beyond what the reservoir may hold. Given the
/// mean, the loops, which stop at the finest step that fits, leave some of
/// it; the reservoir keeps what they leave until it is full, and then every
/// frame is filled out to keep the rate with what its loops left (clause
/// 8.8.2.2), which codes nothing. On 8 tracks of pop music and 3 of rock at
/// 44.1 kHz in stereo, with step 15's `more_bits`, those fill bits took
/// 2.4%, 2.9% and 3.0% of the stream at 64, 128 and 192 kbit/s. The bits a
/// frame leaves come back to the frames after it, a little at a time, as
/// [`steered_more_bits`] asks for a share of what the reservoir holds
/// beyond half of `max_bit_reservoir`.
///
/// Before, each frame asked for step 15's `more_bits` and was offered a
/// quarter of what the reservoir held beyond what it kept,
/// `max_bit_reservoir` less half of `mean_framelength`, or half of
/// `max_bit_reservoir` where that was more (see
/// [`BitReservoir::offered_bits`]); the fill bits fell to 0.5%, 0.4% and
/// 0.4%. Graded with PEAQ (GstPEAQ 0.6.1, black box), the means of the pop
/// tracks were -3.584, -1.087 and -0.283 at 64, 128 and 192 kbit/s, and of
/// the rock tracks and their 3 windows of 3 s with the most frames coded
/// short -3.578, -0.801 and -0.134, against -3.593, -1.184 and -0.310, and
/// -3.584, -0.843 and -0.160, without the offer. Offering all that the
/// reservoir held beyond `max_bit_reservoir - mean_framelength` graded
/// alike, but where the maximum is a mean frame or less, as in mono at 44.1
/// kHz from 132.3 kbit/s, left the reservoir nothing for an attack after
/// another: with the CRC and data streams that leave the audio a few bits
/// a frame, the frames after the first attack took all it held and coded
/// no lines (the test `an_attack_finds_bits_in_the_reservoir_after_another`).
/// Spending what the loops leave within the frame instead was tried too, at
/// 128 kbit/s: trying two finer steps after the inner loop, where the bits
/// do not fall as the step grows (see
/// [`inner_loop`](crate::loops::inner::inner_loop)), found one that fits
/// for about 18% of the channels and graded -1.172 and -0.864, against
/// -1.087 and -0.803 so offered; amplifying, one at a time, the bands whose
/// distortion lies nearest their allowance, or furthest over it, until four
/// in a row do not fit, used the bits as well as the reservoir does but
/// graded -1.234 and -0.948, and took more than twice as long to encode.
///
/// Steered by need, on the tuning set of 51 tracks of 9 kinds of music at
/// 44.1 kHz in stereo, the means were -3.176, -0.707 and -0.096 at 64, 128
/// and 192 kbit/s, against -3.178, -0.744 and -0.118 with step 15's
/// `more_bits` and the offer, better on 26, 47 and 48 tracks, at the same
/// lengths; on the 25 tracks held out from tuning, -3.160, -0.696 and
/// -0.117, against -3.167, -0.728 and -0.129, better on 13, 24 and 24. At
/// 128 kbit/s, PEAQ's total noise-to-mask ratio, loudness of the noise and
/// detection probability gained the most. Its bandwidth of the coding fell
/// on the tuning set by 2.5, 2.6 and 1.5 of its FFT lines on average at
/// 64, 128 and 192 kbit/s, and by 19 at most on a track.
///
/// [`ChannelCoding::within_allowance`]: crate::loops::ChannelCoding::within_allowance
pub fn elements_bits(
    config: &StreamConfig,
    rate: &FrameRate,
    demand: &Demand,
    mean_need: &mut MeanNeed,
    data_bits: u32,
) -> u32 {
    let overhead = frame_overhead_bits(config, data_bits);
    let available = match rate {
        FrameRate::Constant(reservoir) => {
            let need = f64::from(demand.side_info_bits + demand.allowance_bits);
            let ratio = mean_need.ratio(need);
            // The bits of a mean frame beyond those the frame cannot be
            // coded in without, which the need steers.
            let least = i64::from(overhead + demand.least_bits);
            let lines = (mean_bits(config).floor() as i64 - least).max(0);
            let steered = steered_more_bits(reservoir, lines, ratio, demand.ending);
            let asked = more_bits(config, demand, data_bits);
            let more = if asked > 0 {
                asked + steered.max(0)
            } else {
                steered
            };
            let fewest = -((lines as f64 * (1.0 - LEAST_NEED_FACTOR)).floor() as i64);
            reservoir.available_bits(more.max(fewest))
        }
        FrameRate::Variable { .. } => rate.most_bits(),
    };
    available.saturating_sub(overhead)
}

/// `mean_bits`, the bits of a frame at the stream's bitrate.
fn mean_bits(config: &StreamConfig) -> f64 {
    f64::from(config.bits_per_second) * FRAME_SAMPLES as f64
        / f64::from(config.sampling_frequency.hz())
}

/// The frames whose needs make up the running mean of [`MeanNeed`], as a
/// time constant: about 1.5 s at 44.1 kHz.
const NEED_FRAMES: f64 = 64.0;

/// The running mean of the needs of the frames of a stream of constant
/// rate, which [`elements_bits`] steers the bits a frame asks for by (see
/// [`steered_more_bits`]): exponentially weighted, over about
/// [`NEED_FRAMES`] frames.
#[derive(Clone, Copy, Debug, Default)]
pub struct MeanNeed {
    /// The frames left out of the mean so far, up to [`LEFT_OUT_FRAMES`].
    left_out: u32,
    mean: f64,
    frames: f64,
}

impl MeanNeed {
    /// Takes the need of the next frame, in bits, into the mean, and gives
    /// the ratio of that need to the mean. A need below a bit is taken as
    /// a bit. Until [`NEED_FRAMES`] frames have been taken, the mean is that
    /// of all of them, so that the first frames weigh no more than those
    /// after them; and the stream's first [`LEFT_OUT_FRAMES`] frames are
    /// left out of it, with a ratio of 1.
    pub fn ratio(&mut self, need: f64) -> f64 {
        let need = need.max(1.0);
        if self.left_out < LEFT_OUT_FRAMES {
            self.left_out += 1;
            return 1.0;
        }
        self.frames = (self.frames + 1.0).min(NEED_FRAMES);
        self.mean += (need - self.mean) / self.frames;
        need / self.mean
    }
}

/// The frames at the start of a stream that [`MeanNeed`] leaves out, which
/// the model takes as onsets whatever the signal: the first, whose block
/// follows the silence of the encoder's delay, and the second, whose
/// unpredictability and pre-echo control look back on the first's block,
/// half of it that silence. Where they were in the mean, the frames after
/// them, of a steady signal, were taken to need less than it until the mean
/// had forgotten them, and gave up bits: at 32 kHz, a pair of tones alike
/// in both channels was coded so in frames 2 to 5 at 70 dB rather than
/// 72.
const LEFT_OUT_FRAMES: u32 = 2;

/// The bounds of the factor, the square root of a frame's need over the
/// running mean, by which [`steered_more_bits`] scales the bits it steers.
const LEAST_NEED_FACTOR: f64 = 0.5;
const MOST_NEED_FACTOR: f64 = 3.0;

/// The share of what the reservoir holds beyond half of `max_bit_reservoir`
/// that [`steered_more_bits`] asks for.
const RESERVOIR_PULL: f64 = 0.1;

/// `more_bits` at a constant rate for a frame whose need is `ratio` times
/// the running mean of the frames' needs (see [`MeanNeed`]): `lines`, the
/// bits of a mean frame beyond those the frame cannot be coded in without,
/// scaled by the square root of `ratio`, within [`LEAST_NEED_FACTOR`] and
/// [`MOST_NEED_FACTOR`], less `lines`; and [`RESERVOIR_PULL`] of what the
/// reservoir holds beyond half of `max_bit_reservoir`, which keeps it from
/// filling up where frames that need less follow each other, and filling
/// frames out with bits that code nothing (see [`elements_bits`]).
///
/// A frame that needs more than the mean draws on the reservoir, with the
/// pull, only down to a floor that falls as its need rises (see
/// [`reservoir_floor`]). A run of frames that each need a little more than
/// the mean, as a sweep rising in frequency does, would otherwise empty
/// it, and leave nothing for a frame that needs far more after them: at
/// 96 kbit/s in stereo at 44.1 kHz, the frame in which such a sweep was cut
/// off, needing 4.2 times the mean, found 3 bits in the reservoir, and its
/// noise drowned that of the rest of the sweep. In the frames whose blocks
/// reach the end of the input, `ending`, no frame is left to keep bits for,
/// and a frame may draw on all of it.
///
/// Only the bits beyond those the frame cannot do without are steered, so
/// that where the side information and data streams take most of a mean
/// frame, as at the lowest bitrates, its lines are not left without bits;
/// and the reservoir, which starts empty, is not drawn on to keep it half
/// full, which would take bits from the first frames of every stream.
///
/// Graded with PEAQ (GstPEAQ 0.6.1, black box), on 14 of the tuning set's
/// tracks at 44.1 kHz in stereo at 128 kbit/s, the square root raised the
/// mean by 0.028 over step 15's `more_bits` and the offer of
/// [`BitReservoir::offered_bits`], better on every track; a power of 0.25,
/// 0.35 or 0.7 of `ratio` by 0.021, 0.025 and 0.020, and `ratio` itself by
/// -0.004; a power of -0.5, which gives more to the frames that need less,
/// lowered it by 0.069, and the pull alone, without `ratio`, changed it by
/// 0.000. A running mean over 16 frames, or a pull of 0.03, changed it by
/// 0.001 at most. These were graded steering all of `mean_bits`, with a
/// pull both ways, toward half full, and the first frame in the mean;
/// steered as it is, the tuning set graded within 0.004 of that at 64, 128
/// and 192 kbit/s, and better at each. At a mean rate of 128 kbit/s, where
/// each frame's lines are coded within their allowance, the tuning set
/// graded 0.185 lower.
pub fn steered_more_bits(reservoir: &BitReservoir, lines: i64, ratio: f64, ending: bool) -> i64 {
    let factor = ratio.sqrt().clamp(LEAST_NEED_FACTOR, MOST_NEED_FACTOR);
    let (state, max) = (reservoir.state_bits() as f64, reservoir.max_bits() as f64);
    let pull = RESERVOIR_PULL * (state - max / 2.0).max(0.0);
    let drawn = lines as f64 * (factor - 1.0);
    let more = if drawn > 0.0 && !ending {
        (drawn + pull).min((state - reservoir_floor(max, factor)).max(0.0))
    } else {
        drawn + pull
    };
    more.round() as i64
}

/// The bits, of a reservoir of `max_bits`, below which a frame whose need
/// gives [`steered_more_bits`] the factor `factor` does not draw it: half
/// of `max_bits` for a factor of 1, falling evenly to none for
/// [`MOST_NEED_FACTOR`]. A frame that needs no more than the mean, with
/// the pull, which takes only from what lies beyond half, leaves the
/// reservoir at half at least where it holds that much, and with no less
/// than it held where it holds less. Step 15's `more_bits`, where it asks
/// for any, is taken beyond the floor (see [`elements_bits`]).
pub fn reservoir_floor(max_bits: f64, factor: f64) -> f64 {
    max_bits / 2.0 * (MOST_NEED_FACTOR - factor) / (MOST_NEED_FACTOR - 1.0)
}

/// Writes the frame of `elements`, each followed by its SBR payload in
/// `sbr` where it has one, and data stream elements of `data`,
/// spends its bits from the reservoir of `rate`, and gives it to `out`: as
/// long as they take, or longer, with fill elements, where the reservoir
/// would otherwise overflow (clause 8.8.2.2). At a variable or mean rate,
/// the frame is as long as they take, and its header says that the stream
/// is of variable rate.
///
/// # Panics
///
/// If the elements and data take more bytes than the reservoir allows, or
/// than the longest frame: a caller's error.
pub fn write<O: FrameSink + ?Sized>(
    config: &StreamConfig,
    rate: &mut FrameRate,
    elements: &[CodedElement],
    sbr: &[Option<SbrFill>],
    data: &[u8],
    out: &mut O,
) {
    let header_len = config.header_len();
    let configuration = config.channel_configuration;
    let needed =
        header_len + raw_data_block::min_len_with_sbr(configuration, elements, sbr, data.len());
    let (frame_len, buffer_fullness) = match rate {
        FrameRate::Constant(reservoir) => {
            let (shortest, _) = reservoir.frame_len_range();
            let frame_len = shortest.max(needed);
            reservoir.spend(frame_len);
            (frame_len, reservoir.adts_buffer_fullness())
        }
        FrameRate::Variable {
            max_frame_len,
            steering,
            ..
        } => {
            assert!(
                needed <= *max_frame_len,
                "a frame of {needed} bytes, not at most {max_frame_len}"
            );
            if let Some(steering) = steering {
                steering.spend(needed);
            }
            (needed, VARIABLE_RATE_FULLNESS)
        }
    };
    let block =
        raw_data_block::write_with_sbr(configuration, elements, sbr, data, frame_len - header_len);
    match config.adts_header() {
        Some(header) => {
            let mut w = BitWriter::new();
            header.write(&mut w, frame_len, buffer_fullness);
            let mut frame = w.into_bytes();
            if header.protected {
                let crc_check = adts::crc_check(&frame, &block);
                frame.extend_from_slice(&crc_check.to_be_bytes());
            }
            frame.extend_from_slice(&block.bytes);
            out.frame(&frame);
        }
        None => out.frame(&block.bytes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel_configuration::ChannelConfiguration;
    use crate::sampling_frequency::SamplingFrequency;

    #[test]
    fn steering_draws_the_reservoir_no_lower_than_its_floor() {
        let fs = SamplingFrequency::Hz44100;
        let mut reservoir = BitReservoir::new(fs, ChannelConfiguration::Stereo, 128_000, None)
            .expect("a reservoir");
        let max = reservoir.max_bits() as f64;
        let bytes = reservoir.available_bits(0) as usize / 8 - 20;
        // From empty to full, by the 160 bits or so that each frame of 20
        // bytes less than the mean leaves; 2870 bits of a mean frame are
        // steered, as at 128 kbit/s in stereo.
        for _ in 0..80 {
            let state = reservoir.state_bits() as f64;
            for ratio in [0.2f64, 0.9, 1.0, 1.1, 1.5, 2.0, 4.0, 9.0, 30.0] {
                let factor = ratio.sqrt().clamp(LEAST_NEED_FACTOR, MOST_NEED_FACTOR);
                let more = steered_more_bits(&reservoir, 2870, ratio, false) as f64;
                let least = if factor > 1.0 {
                    reservoir_floor(max, factor)
                } else {
                    max / 2.0
                };
                let least = least.min(state);
                assert!(
                    state - more >= least - 0.5,
                    "{state} bits, ratio {ratio}: {more} more, below {least}"
                );
            }
            let (shortest, longest) = reservoir.frame_len_range();
            reservoir.spend(bytes.clamp(shortest, longest));
        }
        assert!(reservoir.state_bits() as f64 > max - 400.0);
    }
}

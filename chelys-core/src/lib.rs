// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! What chelys's encoders share. Use them through their own crates, or
//! `chelys`, which re-export what of this crate their APIs take: the PCM
//! samples the encoders take ([`Sample`], [`NonFiniteSample`]), where some
//! give the streams they code ([`FrameSink`]), and the scale of quality of
//! their variable bitrates ([`quality`]).

mod bitstream;
mod calibration;
mod crc;
mod fft;
mod independent;
mod mdct;
mod psychoacoustic;
pub mod quality;
mod sample;
mod sink;
mod steering;

pub use sample::{NonFiniteSample, Sample};
pub use sink::FrameSink;

/// The code that chelys's encoders share beyond their APIs: the bit writer
/// their bitstreams are written with, the CRC-16 that protects them, the
/// frames a decoder can start at where a caller asks for them, the
/// conversion of samples, the FFT of their psychoacoustic models and
/// filterbanks, the MDCT of their filterbanks, the partitions and spreading
/// function of their psychoacoustic models, the calibration of their
/// quality levels, and the steering of their mean rates. Not part of the
/// API: it follows the encoders, and may change in any release.
#[doc(hidden)]
pub mod __private {
    /// Wraps each module in one that re-exports its public items, as a
    /// private module cannot itself be re-exported.
    macro_rules! reexport {
        ($($module:ident),* $(,)?) => {
            $(pub mod $module {
                pub use crate::$module::*;
            })*
        };
    }
    reexport!(
        bitstream,
        calibration,
        crc,
        fft,
        independent,
        mdct,
        psychoacoustic,
        sample,
        steering,
    );
}

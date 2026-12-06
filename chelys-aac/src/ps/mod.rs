// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! Parametric stereo (PS, ISO/IEC 14496-3, Subpart 8) combined with SBR
//! (Annex 8.A), from its informative encoder description (8.C.6): a pair of
//! channels coded as HE-AAC of their mono signal, with the stereo
//! parameters that a decoder of the baseline version (8.A.4) reconstructs
//! them from.

pub mod bitstream;
#[cfg(any(test, feature = "unstable"))]
pub mod decoder;
pub mod encoder;
pub mod hybrid;
pub mod tables;

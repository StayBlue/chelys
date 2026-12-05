// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! Spectral band replication (SBR, ISO/IEC 14496-3, 4.6.18), from its
//! informative encoder description (4.B.18).

pub mod bitstream;
#[cfg(any(test, feature = "unstable"))]
pub mod decoder;
pub mod encoder;
pub mod envelope;
pub mod frequency;
pub mod noise;
pub mod qmf;
pub mod stream;
pub mod tables;

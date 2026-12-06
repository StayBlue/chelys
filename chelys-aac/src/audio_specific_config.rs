// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! The `AudioSpecificConfig()` of ISO/IEC 14496-3 (Table 1.19), with its
//! `GASpecificConfig()` (Table 4.1): what a decoder of raw frames, as
//! from an MPEG-4 file, needs to be told of the stream.

use chelys_core::__private::bitstream::BitWriter;

use super::channel_configuration::ChannelConfiguration;
use super::sampling_frequency::SamplingFrequency;

/// `audioObjectType` of AAC LC (Table 1.21).
const AAC_LC: u32 = 2;

/// `audioObjectType` of SBR (Table 1.21).
const SBR: u32 = 5;

/// `audioObjectType` of PS, parametric stereo, with SBR (Table 1.21).
const PS: u32 = 29;

/// The `AudioSpecificConfig()` of an AAC LC stream.
///
/// It ends after `GASpecificConfig()`: the optional fields after it,
/// which signal SBR and the like where `bits_to_decode()` leaves room,
/// are not written. Its 16 bits are whole bytes.
pub fn audio_specific_config(
    sampling_frequency: SamplingFrequency,
    channel_configuration: ChannelConfiguration,
) -> Vec<u8> {
    let mut w = BitWriter::new();
    // GetAudioObjectType() (Table 1.20): below 31, no escape.
    w.write(AAC_LC, 5); // audioObjectType
    // samplingFrequencyIndex: not the escape 0xf, so no samplingFrequency.
    w.write(sampling_frequency.index(), 4);
    w.write(channel_configuration.value(), 4); // channelConfiguration
    // audioObjectType is neither 5 nor 29: no SBR fields; 2 is among those
    // of GASpecificConfig().
    // GASpecificConfig()
    ga_specific_config(&mut w);
    debug_assert_eq!(w.bit_len() % 8, 0);
    w.into_bytes()
}

/// The `AudioSpecificConfig()` of a stream of AAC LC at `sampling_frequency`
/// with SBR at twice it, and with parametric stereo where `ps`, signalled
/// hierarchically (clauses 1.6.5.2 and 1.6.6.2, signalling 2.A): of the
/// audio object type of SBR, or of PS, then AAC LC's.
///
/// Spec reading: of signalling 2.A, clause 1.6.5.2 says that "content
/// authors are encouraged to use it only when" a system does not convey
/// the length of the `AudioSpecificConfig()`, while clauses 1.6.5.1.1 and
/// 1.6.6.1.1 recommend it "To ensure that all listeners get the full audio
/// quality". It is used so that a decoder of the HE AAC profile, or the v2
/// profile, is told the stream's tools, rate and channels, and a decoder
/// of AAC alone does not play the core at half the rate, as it would under
/// signalling 2.B or implicit signalling.
///
/// Spec reading: `samplingFrequencyIndex` gives "The sampling frequency
/// used for this audio object" (clause 1.6.3.3), here the core's, the AAC
/// LC that SBR extends, and `extensionSamplingFrequencyIndex` "the output
/// sampling frequency of the extension tool" (clause 1.6.3.8), twice the
/// core's; clause 1.6.5.4 runs SBR downsampled where the two are the same,
/// and so takes the first as the core's. `channelConfiguration` is the
/// core's, under parametric stereo one channel (clause 1.6.6.2).
///
/// It ends after `GASpecificConfig()`, padded to a whole byte with 7 zero
/// bits, fewer than the 11 of an `extensionIdentifier`, which is not read.
pub fn hierarchical(
    sampling_frequency: SamplingFrequency,
    channel_configuration: ChannelConfiguration,
    ps: bool,
) -> Vec<u8> {
    let output = SamplingFrequency::from_hz(2 * sampling_frequency.hz())
        .expect("twice the core's rate, a sampling frequency of SBR");
    let mut w = BitWriter::new();
    w.write(if ps { PS } else { SBR }, 5); // audioObjectType
    w.write(sampling_frequency.index(), 4); // samplingFrequencyIndex
    w.write(channel_configuration.value(), 4); // channelConfiguration
    // audioObjectType is 5 or 29: extensionAudioObjectType is 5.
    w.write(output.index(), 4); // extensionSamplingFrequencyIndex
    w.write(AAC_LC, 5); // audioObjectType, not 22: no extensionChannelConfiguration
    ga_specific_config(&mut w);
    debug_assert_eq!(w.bit_len(), 25);
    while w.bit_len() % 8 != 0 {
        w.write(0, 1);
    }
    w.into_bytes()
}

/// Writes the `GASpecificConfig()` of AAC LC of a `channelConfiguration`
/// other than 0 (Table 4.1).
fn ga_specific_config(w: &mut BitWriter) {
    w.write(0, 1); // frameLengthFlag: 1024 lines, not 960
    w.write(0, 1); // dependsOnCoreCoder
    // extensionFlag: "Shall be '0' for audio object types 1, 2, 3, 4, 6, 7"
    // (clause 4.5.1.1).
    w.write(0, 1);
    // channelConfiguration is not 0, so no program_config_element(); 2 is
    // neither 6 nor 20, so no layerNr. No epConfig, which only the error
    // resilient types have.
}

#[cfg(test)]
mod tests {
    use chelys_core::__private::bitstream::binary_digits;

    use super::*;

    #[test]
    fn spells_its_fields() {
        let config =
            audio_specific_config(SamplingFrequency::Hz48000, ChannelConfiguration::Stereo);
        let fields = [
            "00010", // audioObjectType
            "0011",  // samplingFrequencyIndex
            "0010",  // channelConfiguration
            "0",     // frameLengthFlag
            "0",     // dependsOnCoreCoder
            "0",     // extensionFlag
        ];
        assert_eq!(binary_digits(&config), fields.concat());
        assert_eq!(config, [0x11, 0x90]);
    }

    #[test]
    fn spells_the_fields_of_sbr_and_ps() {
        for (ps, aot) in [(false, "00101"), (true, "11101")] {
            let config = hierarchical(
                SamplingFrequency::Hz22050,
                if ps {
                    ChannelConfiguration::Mono
                } else {
                    ChannelConfiguration::Stereo
                },
                ps,
            );
            let fields = [
                aot,                              // audioObjectType
                "0111",                           // samplingFrequencyIndex
                if ps { "0001" } else { "0010" }, // channelConfiguration
                "0100",                           // extensionSamplingFrequencyIndex
                "00010",                          // audioObjectType
                "000",                            // GASpecificConfig()
                "0000000",                        // to a byte
            ];
            assert_eq!(binary_digits(&config), fields.concat());
        }
    }
}

// Copyright (c) 2026 StayBlue
// SPDX-License-Identifier: MIT

//! A writer that could not finish its file, given back with why.

use std::fmt;

/// A writer that `finish` could not end, given back with why, `W` being the
/// writer and `E` the error: it can be finished again, as with another
/// length or to another output, or given further packets or input first.
/// [`Writer::finish`], [`FragmentedWriter::finish`] and
/// `aac::encode::FragmentedEncoder::finish` give the writer back as it was
/// before the call; `aac::encode::Encoder::finish`, whose output failed
/// once it had ended the stream, gives back the stream it coded,
/// `aac::encode::Encoded`, which writes the file again.
/// [`StreamingWriter::finish`] gives the writer back as it was where the
/// stream cannot end as asked, and where its output failed, a writer that
/// only gives the output back; `aac::encode::StreamingEncoder::finish`,
/// whose output failed, gives the output back.
///
/// [`Writer::finish`]: crate::Writer::finish
/// [`FragmentedWriter::finish`]: crate::FragmentedWriter::finish
/// [`StreamingWriter::finish`]: crate::StreamingWriter::finish
pub struct Unfinished<W, E> {
    // Boxed, as a writer is large for the `Err` of a `Result`.
    writer: Box<W>,
    error: E,
}

impl<W, E> Unfinished<W, E> {
    pub(crate) fn new(writer: W, error: E) -> Self {
        Self {
            writer: Box::new(writer),
            error,
        }
    }

    /// Why the file could not be finished.
    pub fn error(&self) -> &E {
        &self.error
    }

    /// The writer, as it was before the call, or what `finish` gives back
    /// in its place.
    pub fn into_writer(self) -> W {
        *self.writer
    }
}

impl<W, E: fmt::Debug> fmt::Debug for Unfinished<W, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Unfinished")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl<W, E: fmt::Display> fmt::Display for Unfinished<W, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl<W, E: std::error::Error + 'static> std::error::Error for Unfinished<W, E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

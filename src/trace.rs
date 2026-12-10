//! The `--trace` log lines.
//!
//! These are human-readable log lines, not the typed event log: the event log
//! arrives at T-v03-01. `Trace` owns the sequence number, so a line cannot be
//! numbered out of order, and writes to the `Write` it was built with. The
//! binary passes stderr, which keeps stdout answer-only.
//!
//! No line carries a timestamp, so the golden file is an exact comparison.

use std::io::{self, Write};

pub struct Trace<W: Write> {
    writer: W,
    seq: u32,
}

impl<W: Write> Trace<W> {
    pub fn new(writer: W) -> Self {
        Trace { writer, seq: 0 }
    }

    /// Writes one `[trace] <seq> <kind> <fields>` line and flushes it, so a
    /// run that dies later still shows the phases it reached.
    pub fn line(&mut self, kind: &str, fields: &str) -> io::Result<()> {
        self.seq += 1;

        if fields.is_empty() {
            writeln!(self.writer, "[trace] {} {kind}", self.seq)?;
        } else {
            writeln!(self.writer, "[trace] {} {kind} {fields}", self.seq)?;
        }

        self.writer.flush()
    }
}

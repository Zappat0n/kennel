//! The `--trace` log lines.
//!
//! These are human-readable log lines, not the typed event log: the event log
//! is [`crate::context`]. Each line is one loop event, grouped by the step that
//! produced it: `[trace] step=N event=…`. The step belongs to the loop, so the
//! caller supplies it; `Trace` only writes to the `Write` it was built with. The
//! binary passes stderr, which keeps stdout answer-only.
//!
//! No line carries a timestamp, so a golden file is an exact comparison.

use std::io::{self, Write};

pub struct Trace<W: Write> {
    writer: W,
}

impl<W: Write> Trace<W> {
    pub fn new(writer: W) -> Self {
        Trace { writer }
    }

    /// Writes one `[trace] <fields>` line and flushes it, so a run that dies
    /// later still shows the events it reached.
    pub fn line(&mut self, fields: &str) -> io::Result<()> {
        writeln!(self.writer, "[trace] {fields}")?;
        self.writer.flush()
    }
}

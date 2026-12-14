//! The tools built in v0.2 and v0.4, behind one registry.
//!
//! [`registry`] is the only construction path: the CLI and, from T-v02-03, the
//! agent loop resolve every name through [`ToolRegistry::get`]. Seven built-in
//! tools — the calculator, `http_fetch`, `current_time`, `delete_file`, and the
//! three file tools `list_files`, `read_file` and `unzip_file` — plus the dynamic
//! `final_answer` tool a `--output` run adds for its schema.
//!
//! `delete_file` is the example a run gates with `--approve`: it answers a call
//! without touching the filesystem, so approval can be proven without a
//! destructive tool (T-v04-06).
//!
//! [`search_knowledge`] is deliberately not in [`registry`]: it holds a corpus's
//! state connection and embedder, so only `kennel ask --corpus <name>` can build
//! it, and `kennel tools list` never shows a tool the run was not given.
//!
//! The file tools share one confinement rule ([`files`]): every path is relative
//! to `KENNEL_FILE_ROOT`, else the process's current directory, and must resolve
//! inside it.

mod files;

pub mod calculator;
pub mod current_time;
pub mod delete_file;
pub mod final_answer;
pub mod http_fetch;
pub mod list_files;
pub mod read_file;
pub mod search_knowledge;
pub mod unzip_file;

use crate::registry::ToolRegistry;
use crate::tools::calculator::Calculator;
use crate::tools::current_time::CurrentTime;
use crate::tools::delete_file::DeleteFile;
use crate::tools::http_fetch::HttpFetch;
use crate::tools::list_files::ListFiles;
use crate::tools::read_file::ReadFile;
use crate::tools::unzip_file::UnzipFile;

pub fn registry() -> ToolRegistry {
    let mut registry = ToolRegistry::new();

    // The name is a compile-time constant on a built-in, so a failure here is
    // a programming error, not something a caller can recover from.
    registry
        .register(Box::new(Calculator))
        .expect("the built-in calculator registers once");
    registry
        .register(Box::new(CurrentTime))
        .expect("the built-in current_time registers once");
    registry
        .register(Box::new(DeleteFile))
        .expect("the built-in delete_file registers once");
    registry
        .register(Box::new(HttpFetch))
        .expect("the built-in http_fetch registers once");
    registry
        .register(Box::new(ListFiles))
        .expect("the built-in list_files registers once");
    registry
        .register(Box::new(ReadFile))
        .expect("the built-in read_file registers once");
    registry
        .register(Box::new(UnzipFile))
        .expect("the built-in unzip_file registers once");

    registry
}

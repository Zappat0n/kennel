//! The tools built into v0.2, behind one registry.
//!
//! [`registry`] is the only construction path: the CLI and, from T-v02-03, the
//! agent loop resolve every name through [`ToolRegistry::get`]. Three built-in
//! tools — the calculator, `http_fetch` and `current_time` — plus the dynamic
//! `final_answer` tool a `--output` run adds for its schema.
//!
//! [`search_knowledge`] is deliberately not in [`registry`]: it holds a corpus's
//! state connection and embedder, so only `kennel ask --corpus <name>` can build
//! it, and `kennel tools list` never shows a tool the run was not given.

pub mod calculator;
pub mod current_time;
pub mod final_answer;
pub mod http_fetch;
pub mod search_knowledge;

use crate::registry::ToolRegistry;
use crate::tools::calculator::Calculator;
use crate::tools::current_time::CurrentTime;
use crate::tools::http_fetch::HttpFetch;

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
        .register(Box::new(HttpFetch))
        .expect("the built-in http_fetch registers once");

    registry
}

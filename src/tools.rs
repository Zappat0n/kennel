//! The tools built into v0.2, behind one registry.
//!
//! [`registry`] is the only construction path: the CLI and, from T-v02-03, the
//! agent loop resolve every name through [`ToolRegistry::get`]. One built-in
//! tool today; the network and time tools join at T-v02-05.

pub mod calculator;

use crate::registry::ToolRegistry;
use crate::tools::calculator::Calculator;

pub fn registry() -> ToolRegistry {
    let mut registry = ToolRegistry::new();

    // The name is a compile-time constant on a built-in, so a failure here is
    // a programming error, not something a caller can recover from.
    registry
        .register(Box::new(Calculator))
        .expect("the built-in calculator registers once");

    registry
}

//! The tools built into v0.2.
//!
//! One name, one implementation, reached through [`definition`] and [`run`].
//! The registry, its allowlist and the duplicate-name rejection arrive with
//! T-v02-02; until then this is the one lookup path the CLI uses.

pub mod calculator;

use serde_json::Value;

use crate::tool::{Tool, ToolError};
use crate::tools::calculator::Calculator;

fn lookup(name: &str) -> Result<Calculator, ToolError> {
    match name {
        "calculator" => Ok(Calculator),
        other => Err(ToolError::UnknownTool {
            name: other.to_owned(),
        }),
    }
}

pub fn definition(name: &str) -> Result<Value, ToolError> {
    lookup(name).map(|tool| tool.definition())
}

pub fn run(name: &str, args: &Value) -> Result<String, ToolError> {
    lookup(name)?.run(args)
}

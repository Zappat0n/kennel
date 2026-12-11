//! The dynamic `final_answer` tool: a run's structured-output channel.
//!
//! The tool exists only when `kennel ask` was given `--output <schema.json>`.
//! Its parameters are the caller's schema, verbatim, so the model is held to the
//! same document the CLI compiles here. The schema is compiled once, when the
//! tool is built; every call is then checked against that validator.
//!
//! A payload the schema accepts comes back as its own compact JSON string, which
//! is what the run prints and what ends the loop. A payload it rejects is an
//! [`ToolError::Evaluation`], so the model receives `error: …` as an
//! observation and may retry.

use jsonschema::Validator;
use serde_json::{Value, json};

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError};

/// The name the loop watches for; the registry key and the detection predicate
/// are the same string.
pub const NAME: &str = "final_answer";
const DESCRIPTION: &str = "Return the final structured answer matching the required schema.";

pub struct FinalAnswer {
    /// Kept as it was parsed, so the wire definition carries the schema verbatim
    /// rather than a re-derived one.
    schema: Value,
    /// Compiled once at construction: a schema that does not compile never
    /// becomes a tool, so no call can reach an uncompiled document.
    validator: Validator,
}

impl FinalAnswer {
    /// Compiles the schema. The error is returned as it is: the caller decides
    /// that a schema it cannot compile is a usage error, and the message names
    /// the offending keyword.
    pub fn new(schema: Value) -> Result<Self, jsonschema::ValidationError<'static>> {
        let validator = jsonschema::validator_for(&schema)?;

        Ok(FinalAnswer { schema, validator })
    }
}

impl Tool for FinalAnswer {
    fn name(&self) -> &str {
        NAME
    }

    fn description(&self) -> &str {
        DESCRIPTION
    }

    fn definition(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name(),
                "description": self.description(),
                "parameters": self.schema.clone(),
            },
        })
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let errors: Vec<String> = self
            .validator
            .iter_errors(args)
            .map(|error| error.to_string())
            .collect();

        if !errors.is_empty() {
            return Err(ToolError::Evaluation {
                message: errors.join("; "),
            });
        }

        // The compact form of the accepted arguments is the answer: the model
        // already wrote the document, so there is nothing to reshape.
        Ok(args.to_string())
    }
}

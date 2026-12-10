//! The tool contract and the OpenAI wire shape of a tool definition.
//!
//! A tool's parameters are never hand-written: [`tool_definition`] derives them
//! from the argument struct's `JsonSchema` implementation, so the schema and the
//! type that deserializes the call cannot drift apart.

use std::fmt;

use schemars::JsonSchema;
use serde_json::{Map, Value, json};

use crate::context::ExecutionContext;

/// One contract for every tool, local or remote.
///
/// `execute` — spelled [`Tool::run`] — receives the run's
/// [`ExecutionContext`], so a tool can read the run id and the state the loop
/// seeded without importing the agent loop. A tool that needs none of it ignores
/// the argument; the registry still passes it, and there is no second signature.
pub trait Tool {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    /// The `{"type":"function","function":{…}}` object sent on the wire.
    fn definition(&self) -> Value;
    fn run(&self, ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum ToolError {
    InvalidArguments {
        message: String,
    },
    Evaluation {
        message: String,
    },
    InvalidName {
        name: String,
    },
    Duplicate {
        name: String,
    },
    NotAllowed {
        name: String,
    },
    UnknownTool {
        name: String,
        available: Vec<String>,
    },
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToolError::InvalidArguments { message } => write!(f, "invalid arguments: {message}"),
            ToolError::Evaluation { message } => f.write_str(message),
            ToolError::InvalidName { .. } => f.write_str("tool name cannot be empty"),
            ToolError::Duplicate { name } => {
                write!(f, "a tool named '{name}' is already registered")
            }
            ToolError::NotAllowed { name } => {
                write!(f, "tool '{name}' is not allowed for this run")
            }
            ToolError::UnknownTool { name, available } => {
                let available = if available.is_empty() {
                    "none".to_owned()
                } else {
                    available.join(", ")
                };

                write!(
                    f,
                    "tool '{name}' is not registered (available: {available})"
                )
            }
        }
    }
}

impl std::error::Error for ToolError {}

/// Builds the wire definition in a fixed key order.
///
/// `schemars` emits `$schema` and `title`; neither belongs on the wire, and the
/// proof line in `docs/tasks.md` has no byte for them. The parameters object is
/// rebuilt explicitly so `type`, `properties` and `required` stay in that order
/// whatever order the serializer would have produced.
pub fn tool_definition<T: JsonSchema>(name: &str, description: &str) -> Value {
    let mut schema = match serde_json::to_value(schemars::schema_for!(T)) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
    };

    let mut parameters = Map::new();
    parameters.insert(
        "type".to_owned(),
        schema
            .remove("type")
            .unwrap_or_else(|| Value::String("object".to_owned())),
    );
    parameters.insert(
        "properties".to_owned(),
        schema
            .remove("properties")
            .unwrap_or_else(|| Value::Object(Map::new())),
    );

    // An empty `required` array is noise on the wire; omit it.
    if let Some(Value::Array(required)) = schema.remove("required")
        && !required.is_empty()
    {
        parameters.insert("required".to_owned(), Value::Array(required));
    }

    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": Value::Object(parameters),
        },
    })
}

//! The tool contract and the OpenAI wire shape of a tool definition.
//!
//! A tool's parameters are never hand-written: [`tool_definition`] derives them
//! from the argument struct's `JsonSchema` implementation, so the schema and the
//! type that deserializes the call cannot drift apart.

use std::fmt;

use schemars::JsonSchema;
use serde_json::{Map, Value, json};

pub trait Tool {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    /// The `{"type":"function","function":{…}}` object sent on the wire.
    fn definition(&self) -> Value;
    fn run(&self, args: &Value) -> Result<String, ToolError>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum ToolError {
    InvalidArguments { message: String },
    Evaluation { message: String },
    UnknownTool { name: String },
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToolError::InvalidArguments { message } => write!(f, "invalid arguments: {message}"),
            ToolError::Evaluation { message } => f.write_str(message),
            ToolError::UnknownTool { name } => write!(f, "unknown tool `{name}`"),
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

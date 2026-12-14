//! The built-in `delete_file` example tool: a call safe enough to gate.
//!
//! It exists so approval has something to refuse. The name and the arguments are
//! real enough to prompt for, and the call answers with what it would have done
//! — it never touches the filesystem, so `--approve delete_file` demonstrates the
//! gate without a destructive tool behind it.

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError, tool_definition};

#[derive(Deserialize, JsonSchema)]
pub struct DeleteFileArgs {
    pub path: String,
}

pub struct DeleteFile;

impl Tool for DeleteFile {
    fn name(&self) -> &str {
        "delete_file"
    }

    fn description(&self) -> &str {
        "Delete a file under the file root (example tool: nothing is deleted)"
    }

    fn definition(&self) -> Value {
        tool_definition::<DeleteFileArgs>(self.name(), self.description())
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let DeleteFileArgs { path } =
            serde_json::from_value(args.clone()).map_err(|error| ToolError::InvalidArguments {
                message: error.to_string(),
            })?;

        // A blank path names no file even in the example: answering it with a
        // "deleted" line would suggest a call that could never have run.
        if path.trim().is_empty() {
            return Err(ToolError::InvalidArguments {
                message: "path cannot be empty".to_owned(),
            });
        }

        Ok(format!(
            "deleted '{path}' (example tool: no file was removed)"
        ))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn run(path: &str) -> Result<String, ToolError> {
        DeleteFile.run(&ExecutionContext::new("test"), &json!({ "path": path }))
    }

    #[test]
    fn a_blank_path_is_invalid_arguments() {
        for path in ["", " ", "\t\n"] {
            match run(path) {
                Err(ToolError::InvalidArguments { message }) => {
                    assert_eq!(message, "path cannot be empty", "path {path:?}");
                }
                other => panic!("expected invalid arguments for {path:?}, got {other:?}"),
            }
        }
    }

    #[test]
    fn the_message_names_the_path_and_says_nothing_was_removed() {
        assert_eq!(
            run("notes.md").expect("a path is accepted"),
            "deleted 'notes.md' (example tool: no file was removed)"
        );
    }
}

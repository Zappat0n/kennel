//! The built-in `list_files` tool: one directory, names only.
//!
//! The listing is a structure query, not a walk: one level, sorted by file name,
//! with a trailing `/` on every real directory. A symlink to a directory inside
//! the root is listed like any other entry and is never entered, so a listing
//! cannot follow a link out of the root and cannot recurse without bound.

use std::fs;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError, tool_definition};
use crate::tools::files;

#[derive(Deserialize, JsonSchema)]
pub struct ListFilesArgs {
    pub path: String,
}

pub struct ListFiles;

impl Tool for ListFiles {
    fn name(&self) -> &str {
        "list_files"
    }

    fn description(&self) -> &str {
        "List the entries of a directory under the file root"
    }

    fn definition(&self) -> Value {
        tool_definition::<ListFilesArgs>(self.name(), self.description())
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let ListFilesArgs { path } =
            serde_json::from_value(args.clone()).map_err(|error| ToolError::InvalidArguments {
                message: error.to_string(),
            })?;

        let root = files::root()?;
        let directory = files::resolve_existing(&root, &path)?;

        let metadata = fs::metadata(&directory).map_err(|error| ToolError::Evaluation {
            message: format!("cannot read '{path}': {error}"),
        })?;

        if !metadata.is_dir() {
            return Err(ToolError::Evaluation {
                message: format!("not a directory: '{path}'"),
            });
        }

        let entries = read_entries(&directory, &path)?;

        Ok(render(entries))
    }
}

/// `(name, is directory)` for one level, in file-name order.
fn read_entries(directory: &std::path::Path, path: &str) -> Result<Vec<(String, bool)>, ToolError> {
    let listing = fs::read_dir(directory).map_err(|error| ToolError::Evaluation {
        message: format!("cannot read '{path}': {error}"),
    })?;

    let mut entries: Vec<(String, bool)> = Vec::new();

    for entry in listing {
        let entry = entry.map_err(|error| ToolError::Evaluation {
            message: format!("cannot read '{path}': {error}"),
        })?;

        // `file_type` is the entry's own type, so a symlink to a directory is
        // not a directory here: it is listed and never walked.
        let is_dir = entry
            .file_type()
            .map_err(|error| ToolError::Evaluation {
                message: format!("cannot read '{path}': {error}"),
            })?
            .is_dir();

        entries.push((entry.file_name().to_string_lossy().into_owned(), is_dir));
    }

    entries.sort_by(|left, right| left.0.cmp(&right.0));

    Ok(entries)
}

fn render(entries: Vec<(String, bool)>) -> String {
    entries
        .into_iter()
        .map(|(name, is_dir)| if is_dir { format!("{name}/") } else { name })
        .collect::<Vec<String>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_is_marked_with_a_trailing_slash_and_a_file_is_not() {
        let entries = vec![
            ("archive.zip".to_owned(), false),
            ("data.csv".to_owned(), false),
            ("notes.md".to_owned(), false),
            ("nested".to_owned(), true),
        ];

        assert_eq!(render(entries), "archive.zip\ndata.csv\nnotes.md\nnested/");
    }

    #[test]
    fn an_empty_directory_renders_nothing_at_all() {
        assert_eq!(render(Vec::new()), "");
    }
}

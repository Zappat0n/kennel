//! The built-in `read_file` tool: one UTF-8 text file with numbered lines.
//!
//! Text, CSV and JSON are all text, so there is no per-format branch: the file
//! is decoded as UTF-8 and printed one numbered line at a time. The 1 MiB cap is
//! checked twice — on the size the filesystem reports and on the bytes actually
//! read — so a file that grows between the two is still refused rather than
//! truncated, and a very large file is never buffered whole.

use std::fs;
use std::io::Read;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError, tool_definition};
use crate::tools::files;

/// The most this tool will read. One MiB holds a whole source file, a CSV
/// export or a schema; past it the model is better served by a search than by a
/// dump, and the error names the limit rather than silently cutting.
const MAX_FILE_BYTES: u64 = 1024 * 1024;

#[derive(Deserialize, JsonSchema)]
pub struct ReadFileArgs {
    pub path: String,
}

pub struct ReadFile;

impl Tool for ReadFile {
    fn name(&self) -> &str {
        "read_file"
    }

    fn description(&self) -> &str {
        "Read a UTF-8 text file under the file root with line numbers"
    }

    fn definition(&self) -> Value {
        tool_definition::<ReadFileArgs>(self.name(), self.description())
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let ReadFileArgs { path } =
            serde_json::from_value(args.clone()).map_err(|error| ToolError::InvalidArguments {
                message: error.to_string(),
            })?;

        let root = files::root()?;
        let file = files::resolve_existing(&root, &path)?;

        let metadata = fs::metadata(&file).map_err(|error| ToolError::Evaluation {
            message: format!("cannot read '{path}': {error}"),
        })?;

        if !metadata.is_file() {
            return Err(ToolError::Evaluation {
                message: format!("not a file: '{path}'"),
            });
        }

        if metadata.len() > MAX_FILE_BYTES {
            return Err(too_large(&path, metadata.len()));
        }

        let text = read_utf8(&file, &path)?;

        Ok(numbered(&text))
    }
}

/// Reads at most one byte past the cap, so the cap is decided on bytes that
/// exist rather than on a size the filesystem reported earlier.
fn read_utf8(file: &std::path::Path, path: &str) -> Result<String, ToolError> {
    let handle = fs::File::open(file).map_err(|error| ToolError::Evaluation {
        message: format!("cannot read '{path}': {error}"),
    })?;

    let mut reader = handle.take(MAX_FILE_BYTES + 1);
    let mut bytes = Vec::new();

    reader
        .read_to_end(&mut bytes)
        .map_err(|error| ToolError::Evaluation {
            message: format!("cannot read '{path}': {error}"),
        })?;

    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(too_large(path, bytes.len() as u64));
    }

    String::from_utf8(bytes).map_err(|_| ToolError::Evaluation {
        message: format!("'{path}' is not valid UTF-8"),
    })
}

/// `1  # Notes` — the line number right-aligned to the width of the last line's
/// number, two spaces, then the line as it appears in the file. An empty file
/// prints nothing, and an empty line prints only its number: the separator is
/// not spent on a line with no content, so no proof line ends in blank space.
fn numbered(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let width = lines.len().to_string().len();

    lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            let number = index + 1;

            if line.is_empty() {
                format!("{number:>width$}")
            } else {
                format!("{number:>width$}  {line}")
            }
        })
        .collect::<Vec<String>>()
        .join("\n")
}

fn too_large(path: &str, bytes: u64) -> ToolError {
    ToolError::Evaluation {
        message: format!("file '{path}' is {bytes} bytes, over the {MAX_FILE_BYTES}-byte limit"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_width_is_the_digit_count_of_the_last_line_number() {
        assert_eq!(numbered("a\nb\nc"), "1  a\n2  b\n3  c");

        let ten = (1..=10)
            .map(|line| line.to_string())
            .collect::<Vec<String>>()
            .join("\n");

        assert_eq!(
            numbered(&ten),
            " 1  1\n 2  2\n 3  3\n 4  4\n 5  5\n 6  6\n 7  7\n 8  8\n 9  9\n10  10"
        );
    }

    #[test]
    fn a_blank_line_keeps_its_number_and_nothing_else() {
        assert_eq!(numbered("a\n\nb"), "1  a\n2\n3  b");
    }

    #[test]
    fn an_empty_file_prints_nothing() {
        assert_eq!(numbered(""), "");
        assert_eq!(numbered("\n"), "1");
    }

    #[test]
    fn unicode_lines_keep_their_text_and_consecutive_numbering() {
        assert_eq!(numbered("café\nnaïve"), "1  café\n2  naïve");
    }

    #[test]
    fn a_trailing_newline_does_not_add_a_line() {
        assert_eq!(numbered("a\n"), "1  a");
    }
}

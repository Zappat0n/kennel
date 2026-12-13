//! The built-in `unzip_file` tool: one archive, expanded inside the file root.
//!
//! The guards run in this order, and every one of them is a typed error:
//!
//! 1. the archive resolves inside the root and is a regular file no larger than
//!    [`MAX_ARCHIVE_BYTES`];
//! 2. the entry count is at most [`MAX_ENTRIES`];
//! 3. every entry name is validated — absolute, `..`, backslash and
//!    drive-prefixed names are zip-slip and are refused with the name;
//! 4. every entry's **declared** uncompressed size is at most
//!    [`MAX_ENTRY_BYTES`] and their sum at most [`MAX_TOTAL_BYTES`];
//! 5. every target resolves inside the root and none exists yet — the whole set
//!    is checked before the first byte is written;
//! 6. only then is the destination created and each entry extracted, with the
//!    per-entry read bounded to one byte past the cap and the actual bytes
//!    counted against both caps, so a header that lies about its size cannot
//!    bypass the declared check.
//!
//! Directory entries are validated like any other name and produce no output
//! line; a file's parents are created as needed. The output is one relative path
//! per extracted file, in archive order.

use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use zip::ZipArchive;

use crate::context::ExecutionContext;
use crate::tool::{Tool, ToolError, tool_definition};
use crate::tools::files;

/// Entries refused above this count, before any entry is read. A hundred files
/// is a bundle a model asked to read; thousands is an archive to unpack by hand.
const MAX_ENTRIES: usize = 100;

/// Uncompressed bytes one entry may declare or produce.
const MAX_ENTRY_BYTES: u64 = 1024 * 1024;

/// Uncompressed bytes the whole archive may declare or produce.
const MAX_TOTAL_BYTES: u64 = 10 * 1024 * 1024;

/// The archive file itself. A compressed bomb is small, but a 2 GB upload is
/// still refused here, before the reader is handed to the zip parser.
const MAX_ARCHIVE_BYTES: u64 = 10 * 1024 * 1024;

#[derive(Deserialize, JsonSchema)]
pub struct UnzipFileArgs {
    pub path: String,
    /// Where to extract, relative to the file root; absent means its stem.
    pub dest: Option<String>,
}

/// One entry that will be written. Resolved in pass one, written in pass two.
struct Entry {
    index: usize,
    name: String,
    target: PathBuf,
}

pub struct UnzipFile;

impl Tool for UnzipFile {
    fn name(&self) -> &str {
        "unzip_file"
    }

    fn description(&self) -> &str {
        "Extract a zip archive under the file root"
    }

    fn definition(&self) -> Value {
        tool_definition::<UnzipFileArgs>(self.name(), self.description())
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let UnzipFileArgs { path, dest } =
            serde_json::from_value(args.clone()).map_err(|error| ToolError::InvalidArguments {
                message: error.to_string(),
            })?;

        let root = files::root()?;
        let archive_path = files::resolve_existing(&root, &path)?;

        let metadata = fs::metadata(&archive_path).map_err(|error| ToolError::Evaluation {
            message: format!("cannot read '{path}': {error}"),
        })?;

        if !metadata.is_file() {
            return Err(ToolError::Evaluation {
                message: format!("not a file: '{path}'"),
            });
        }

        if metadata.len() > MAX_ARCHIVE_BYTES {
            return Err(ToolError::Evaluation {
                message: format!(
                    "archive '{path}' is {} bytes, over the {MAX_ARCHIVE_BYTES}-byte limit",
                    metadata.len()
                ),
            });
        }

        let file = fs::File::open(&archive_path).map_err(|error| ToolError::Evaluation {
            message: format!("cannot read '{path}': {error}"),
        })?;

        let mut archive = ZipArchive::new(file).map_err(|error| ToolError::Evaluation {
            message: format!("cannot read the archive '{path}': {error}"),
        })?;

        let count = archive.len();

        if count > MAX_ENTRIES {
            return Err(ToolError::Evaluation {
                message: format!(
                    "archive '{path}' has {count} entries, over the {MAX_ENTRIES}-entry limit"
                ),
            });
        }

        let destination = match dest {
            Some(dest) => dest,
            None => default_dest(&path)?,
        };
        let destination = files::resolve_new(&root, &destination)?;

        let entries = inspect(&mut archive, &root, &destination, &path)?;

        // Every target, before anything is written: a half-extracted archive
        // would leave the root in a state no later call can undo.
        for entry in &entries {
            if fs::symlink_metadata(&entry.target).is_ok() {
                return Err(ToolError::Evaluation {
                    message: format!(
                        "refusing to overwrite '{}'",
                        files::display(&root, &entry.target)
                    ),
                });
            }
        }

        files::create_dir(&root, &destination)?;

        extract(&mut archive, &root, &entries, &path)
    }
}

/// Pass one: validate every name, both cap arithmetic and every target, without
/// opening a destination or writing a byte.
fn inspect(
    archive: &mut ZipArchive<fs::File>,
    root: &Path,
    destination: &Path,
    path: &str,
) -> Result<Vec<Entry>, ToolError> {
    let mut entries = Vec::new();
    let mut declared_total = 0;

    for index in 0..archive.len() {
        let entry = entry_at(archive, index, path)?;
        let name = entry_name(&entry, index, path)?;
        let relative = slipped_or_relative(&name)?;

        // `zip`'s own check is the second opinion: it also rejects a name with a
        // NUL byte, which a `Path` alone would carry through.
        if entry.enclosed_name().is_none() {
            return Err(slip(&name));
        }

        // Directory entries are named and validated, then produce no line and
        // no directory of their own: the files beneath them create their
        // parents, and an empty directory is not worth an output line.
        if entry.is_dir() {
            continue;
        }

        let size = entry.size();

        if size > MAX_ENTRY_BYTES {
            return Err(ToolError::Evaluation {
                message: format!(
                    "entry '{name}' declares {size} bytes, over the {MAX_ENTRY_BYTES}-byte limit"
                ),
            });
        }

        declared_total = total_after(declared_total, size, path)?;

        let target = destination.join(&relative);

        // Lexical insurance: a validated relative entry under a destination
        // that was proved inside the root cannot escape, and this says so.
        if !target.starts_with(root) {
            return Err(slip(&name));
        }

        entries.push(Entry {
            index,
            name,
            target,
        });
    }

    Ok(entries)
}

/// Pass two: read each entry with a bounded reader and write it, counting the
/// bytes that actually arrive as well as the ones the header declared.
fn extract(
    archive: &mut ZipArchive<fs::File>,
    root: &Path,
    entries: &[Entry],
    path: &str,
) -> Result<String, ToolError> {
    let mut written = Vec::new();
    let mut actual_total = 0;

    // Each entry is re-opened by index: a `ZipFile` borrows the archive, and
    // pass one already proved every index is readable.
    for inspected in entries {
        let mut source = entry_at(archive, inspected.index, path)?;

        let mut reader = source.by_ref().take(MAX_ENTRY_BYTES + 1);
        let mut bytes = Vec::new();

        reader
            .read_to_end(&mut bytes)
            .map_err(|error| ToolError::Evaluation {
                message: format!(
                    "cannot read entry '{}' of '{path}': {error}",
                    inspected.name
                ),
            })?;

        let actual = bytes.len() as u64;

        if actual > MAX_ENTRY_BYTES {
            return Err(ToolError::Evaluation {
                message: format!(
                    "entry '{}' expands past the {MAX_ENTRY_BYTES}-byte limit",
                    inspected.name
                ),
            });
        }

        actual_total = total_after(actual_total, actual, path)?;

        if let Some(parent) = inspected.target.parent() {
            fs::create_dir_all(parent).map_err(|error| ToolError::Evaluation {
                message: format!("cannot create '{}': {error}", files::display(root, parent)),
            })?;
        }

        fs::write(&inspected.target, &bytes).map_err(|error| ToolError::Evaluation {
            message: format!(
                "cannot write '{}': {error}",
                files::display(root, &inspected.target)
            ),
        })?;

        written.push(files::display(root, &inspected.target));
    }

    Ok(written.join("\n"))
}

fn entry_at<'a>(
    archive: &'a mut ZipArchive<fs::File>,
    index: usize,
    path: &str,
) -> Result<zip::read::ZipFile<'a, fs::File>, ToolError> {
    archive
        .by_index(index)
        .map_err(|error| ToolError::Evaluation {
            message: format!("cannot read entry {index} of '{path}': {error}"),
        })
}

fn entry_name(
    entry: &zip::read::ZipFile<'_, fs::File>,
    index: usize,
    path: &str,
) -> Result<String, ToolError> {
    entry
        .name()
        .map(|name| name.into_owned())
        .map_err(|error| ToolError::Evaluation {
            message: format!("cannot read the name of entry {index} of '{path}': {error}"),
        })
}

/// Refuses the four ways an entry name leaves the destination behind: it is
/// absolute, it climbs with `..`, it uses a backslash separator, or it opens
/// with a drive letter. `zip`'s `enclosed_name` would strip the parent
/// components instead of reporting them, which hides the attempt.
fn slipped_or_relative(name: &str) -> Result<PathBuf, ToolError> {
    if name.trim().is_empty() {
        return Err(ToolError::Evaluation {
            message: "the archive holds an entry with an empty name".to_owned(),
        });
    }

    if name.contains('\\') || has_drive_prefix(name) {
        return Err(slip(name));
    }

    let relative = Path::new(name);

    for component in relative.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::RootDir | Component::Prefix(_) | Component::ParentDir => {
                return Err(slip(name));
            }
        }
    }

    Ok(relative.to_path_buf())
}

fn has_drive_prefix(name: &str) -> bool {
    let mut characters = name.chars();

    matches!(
        (characters.next(), characters.next()),
        (Some(letter), Some(':')) if letter.is_ascii_alphabetic()
    )
}

fn slip(name: &str) -> ToolError {
    ToolError::Evaluation {
        message: format!("entry '{name}' escapes the destination"),
    }
}

fn total_after(total: u64, bytes: u64, path: &str) -> Result<u64, ToolError> {
    let sum = total
        .checked_add(bytes)
        .ok_or_else(|| total_overflow(path))?;

    if sum > MAX_TOTAL_BYTES {
        return Err(total_overflow(path));
    }

    Ok(sum)
}

fn total_overflow(path: &str) -> ToolError {
    ToolError::Evaluation {
        message: format!("archive '{path}' expands to more than {MAX_TOTAL_BYTES} bytes"),
    }
}

/// The archive's own name, without its extension: `tests/archive.zip` extracts
/// to `archive/` under the root.
fn default_dest(path: &str) -> Result<String, ToolError> {
    let stem = Path::new(path)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned());

    match stem {
        Some(stem) if !stem.is_empty() => Ok(stem),
        _ => Err(ToolError::InvalidArguments {
            message: format!("cannot derive a destination from '{path}'; pass dest"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluation<T: std::fmt::Debug>(result: Result<T, ToolError>) -> String {
        match result {
            Err(ToolError::Evaluation { message }) => message,
            other => panic!("expected an evaluation error, got {other:?}"),
        }
    }

    #[test]
    fn an_absolute_entry_name_is_zip_slip() {
        assert_eq!(
            evaluation(slipped_or_relative("/etc/passwd")),
            "entry '/etc/passwd' escapes the destination"
        );
    }

    #[test]
    fn a_climbing_entry_name_is_zip_slip() {
        assert_eq!(
            evaluation(slipped_or_relative("../evil.txt")),
            "entry '../evil.txt' escapes the destination"
        );
        assert_eq!(
            evaluation(slipped_or_relative("a/../../evil.txt")),
            "entry 'a/../../evil.txt' escapes the destination"
        );
    }

    #[test]
    fn a_backslash_or_drive_prefixed_entry_name_is_zip_slip() {
        assert_eq!(
            evaluation(slipped_or_relative("..\\evil.txt")),
            "entry '..\\evil.txt' escapes the destination"
        );
        assert_eq!(
            evaluation(slipped_or_relative("C:/evil.txt")),
            "entry 'C:/evil.txt' escapes the destination"
        );
    }

    #[test]
    fn a_relative_entry_name_is_accepted() {
        assert_eq!(
            slipped_or_relative("nested/hello.txt").expect("a plain relative name"),
            PathBuf::from("nested/hello.txt")
        );
        assert_eq!(
            slipped_or_relative("./hello.txt").expect("a leading current-directory component"),
            PathBuf::from("./hello.txt")
        );
    }

    #[test]
    fn a_blank_entry_name_is_refused() {
        assert_eq!(
            evaluation(slipped_or_relative("")),
            "the archive holds an entry with an empty name"
        );
    }

    #[test]
    fn the_total_cap_is_exact_and_never_overflows() {
        assert_eq!(
            total_after(MAX_TOTAL_BYTES - 1, 1, "a.zip").expect("exactly the cap"),
            MAX_TOTAL_BYTES
        );
        assert_eq!(
            evaluation(total_after(MAX_TOTAL_BYTES, 1, "a.zip")),
            "archive 'a.zip' expands to more than 10485760 bytes"
        );
        assert_eq!(
            evaluation(total_after(u64::MAX, 1, "a.zip")),
            "archive 'a.zip' expands to more than 10485760 bytes"
        );
    }

    #[test]
    fn the_default_destination_is_the_archive_stem_under_the_root() {
        assert_eq!(default_dest("archive.zip").expect("a zip name"), "archive");
        assert_eq!(
            default_dest("tests/fixtures/workspace/archive.zip").expect("a nested zip name"),
            "archive"
        );
    }
}

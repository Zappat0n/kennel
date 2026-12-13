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
//! 5. every target resolves inside the root through its deepest existing
//!    ancestor, no two entries share a target, and none exists yet — the whole
//!    set is checked before the first byte is written;
//! 6. only then is the destination created and each entry extracted, with each
//!    entry's parent re-proved inside the root after it is created, the
//!    per-entry read bounded to one byte past the cap and the actual bytes
//!    counted against both caps, so a header that lies about its size cannot
//!    bypass the declared check;
//! 7. a failure after the first byte was written undoes the call: the files it
//!    wrote are removed, then the directories it created, deepest first, so the
//!    root is left as it was found.
//!
//! Directory entries are validated like any other name and produce no output
//! line; a file's parents are created as needed. An archive with no file
//! entries writes nothing, not even the destination directory: the call reports
//! success and leaves the root as it found it. The output is one relative path
//! per extracted file, in archive order.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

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

        let mut rollback = Rollback::default();
        rollback.record_missing(&destination);

        let extracted = extract(
            &mut archive,
            &root,
            &destination,
            &entries,
            &path,
            &mut rollback,
        );

        extracted.map_err(|error| rollback.undo(error, &root))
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
    let mut seen = HashMap::new();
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

        // The name is valid, but the tree it lands in may not be: this proves
        // the deepest existing ancestor of the target is inside the root, so a
        // parent symlinked out of it is refused before anything is created.
        files::ensure_inside(root, &target, &name)?;

        // Two names that differ only by a `.` component resolve to one path, so
        // the overwrite refusal below — which asks the filesystem what exists —
        // cannot see the second: both targets are absent when it runs, and the
        // second write would replace the first with the call still succeeding.
        if let Some(first) = seen.insert(target.clone(), name.clone()) {
            return Err(ToolError::Evaluation {
                message: format!(
                    "duplicate entry target '{}': '{first}' and '{name}'",
                    files::display(root, &target)
                ),
            });
        }

        entries.push(Entry {
            index,
            name,
            target,
        });
    }

    Ok(entries)
}

/// Pass two: create the destination, then read each entry with a bounded reader
/// and write it, counting the bytes that actually arrive as well as the ones the
/// header declared. Everything it creates is recorded in `rollback` before it is
/// touched, so a failure part-way leaves nothing behind.
fn extract(
    archive: &mut ZipArchive<fs::File>,
    root: &Path,
    destination: &Path,
    entries: &[Entry],
    path: &str,
    rollback: &mut Rollback,
) -> Result<String, ToolError> {
    // An archive with no file entries has nothing to write, and a destination
    // directory created for nothing is a side effect the caller would have to
    // undo by hand: the call reports success and leaves the root as it found it.
    if entries.is_empty() {
        return Ok(String::new());
    }

    files::create_dir(root, destination)?;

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
            rollback.record_missing(parent);

            // Pass one proved the tree as it was; this is the post-creation
            // proof for this entry's parents, so a directory that became a
            // symlink out of the root since then is caught before the write.
            files::create_dir(root, parent)?;
        }

        // Recorded before the write: a write that fails half-way still leaves a
        // file behind, and it is this call's to remove.
        rollback.record_file(&inspected.target);

        // `create_new` instead of `fs::write`: the target was proved absent in
        // pass one, so a path that exists now appeared in the window between the
        // passes, and one of those is a symlink to somewhere else. Following it
        // would write outside the root, which is the hole pass one's
        // `symlink_metadata` check cannot close for the write that follows it.
        let mut handle = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&inspected.target)
            .map_err(|error| cannot_write(root, &inspected.target, error))?;

        handle
            .write_all(&bytes)
            .map_err(|error| cannot_write(root, &inspected.target, error))?;

        written.push(files::display(root, &inspected.target));
    }

    Ok(written.join("\n"))
}

/// What one call created, so a failure after the first write can be undone.
///
/// Nothing that existed before the call is ever recorded here: every file was
/// proved absent by pass one and every directory was absent when it was
/// recorded, and each removal re-checks the path before touching it.
#[derive(Default)]
struct Rollback {
    /// Files this call wrote, in the order it wrote them.
    files: Vec<PathBuf>,
    /// Directories this call created, in the order it recorded them. Removal
    /// sorts them deepest first, because a directory can only go once the one
    /// beneath it is empty and the destination is recorded before the parents
    /// of the first entry.
    directories: Vec<PathBuf>,
}

impl Rollback {
    /// Records every missing ancestor of `directory`, without creating any of
    /// them: the caller creates the chain and reports a failure itself, so a
    /// chain that was only half created is still removed.
    fn record_missing(&mut self, directory: &Path) {
        let mut ancestor = directory;

        while fs::symlink_metadata(ancestor).is_err() {
            self.directories.push(ancestor.to_path_buf());

            match ancestor.parent() {
                Some(parent) => ancestor = parent,
                None => return,
            }
        }
    }

    fn record_file(&mut self, target: &Path) {
        self.files.push(target.to_path_buf());
    }

    /// Removes what this call created and returns the error that stopped it.
    ///
    /// The error that caused the failure is what the caller sees, whole and with
    /// its type; a cleanup failure is appended to its message instead of
    /// replacing it, because losing the cause to report the cleanup would hide
    /// why the call failed in the first place.
    fn undo(&self, error: ToolError, root: &Path) -> ToolError {
        let mut failures = Vec::new();

        for file in self.files.iter().rev() {
            remove_created(root, file, &mut failures);
        }

        let mut directories: Vec<&PathBuf> = self.directories.iter().collect();
        directories.sort_by_key(|directory| std::cmp::Reverse(directory.components().count()));

        for directory in directories {
            remove_created(root, directory, &mut failures);
        }

        if failures.is_empty() {
            return error;
        }

        match error {
            ToolError::Evaluation { message } => ToolError::Evaluation {
                message: format!("{message}; rollback also failed: {}", failures.join("; ")),
            },
            other => other,
        }
    }
}

/// Removes one path this call created. A path that is already gone is skipped,
/// and one that is now a symlink is left alone: neither is what this call wrote,
/// and a removal never follows a link. A directory goes only when it is empty,
/// so nothing this call did not create can be carried off with it.
fn remove_created(root: &Path, path: &Path, failures: &mut Vec<String>) {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(_) => return,
    };

    if metadata.file_type().is_symlink() {
        return;
    }

    let removed = if metadata.is_dir() {
        fs::remove_dir(path)
    } else {
        fs::remove_file(path)
    };

    match removed {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => failures.push(format!(
            "cannot remove '{}': {error}",
            files::display(root, path)
        )),
    }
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
///
/// The component walk is [`files::validate_relative`], shared with the file
/// tools' `path` argument, so the accept/refuse rule lives in one place; only
/// the wording is this module's, because an entry that slips is named as an
/// archive entry. A blank name needs no check of its own here — the walk
/// refuses it and the refusal is what names it.
fn slipped_or_relative(name: &str) -> Result<PathBuf, ToolError> {
    if name.contains('\\') || has_drive_prefix(name) {
        return Err(slip(name));
    }

    match files::validate_relative(name) {
        Ok(relative) => Ok(relative.to_path_buf()),
        Err(files::Refusal::Empty) => Err(ToolError::Evaluation {
            message: "the archive holds an entry with an empty name".to_owned(),
        }),
        Err(files::Refusal::Parent | files::Refusal::Absolute) => Err(slip(name)),
    }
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

/// A target the call could not write, named the way it was requested. The open
/// and the write are one failure to the caller: either way the file is this
/// call's to remove.
fn cannot_write(root: &Path, target: &Path, error: io::Error) -> ToolError {
    ToolError::Evaluation {
        message: format!("cannot write '{}': {error}", files::display(root, target)),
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

    /// Pass two is the half of the guard a hostile tree cannot reach through
    /// `run`, because pass one refuses it first: it exists for the window
    /// between the two passes. This drives `extract` with the tree as it is
    /// after that window has opened, and checks that the refusal is rolled back
    /// rather than left beside a half-extracted archive.
    #[cfg(unix)]
    #[test]
    fn a_parent_refused_in_pass_two_rolls_back_the_entry_written_before_it() {
        let directory = tempfile::tempdir().expect("the test creates a temp directory");
        let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");
        let outside = tempfile::tempdir().expect("the test creates a second temp directory");
        let outside = fs::canonicalize(outside.path()).expect("the second temp directory resolves");

        fs::create_dir(root.join("dest")).expect("the test creates the destination");
        std::os::unix::fs::symlink(&outside, root.join("dest/out"))
            .expect("the test creates a directory symlink");

        let archive_path = root.join("race.zip");
        let file = fs::File::create(&archive_path).expect("the test creates the archive");
        let mut writer = zip::ZipWriter::new(file);

        for (name, bytes) in [("ok.txt", &b"ok\n"[..]), ("out/new.txt", b"new\n")] {
            writer
                .start_file(name, zip::write::SimpleFileOptions::default())
                .expect("the test starts an entry");
            writer.write_all(bytes).expect("the test writes an entry");
        }

        writer.finish().expect("the test finishes the archive");

        let file = fs::File::open(&archive_path).expect("the test opens the archive");
        let mut archive = ZipArchive::new(file).expect("the test reads the archive");
        let destination = root.join("dest");
        let entries = vec![
            Entry {
                index: 0,
                name: "ok.txt".to_owned(),
                target: destination.join("ok.txt"),
            },
            Entry {
                index: 1,
                name: "out/new.txt".to_owned(),
                target: destination.join("out/new.txt"),
            },
        ];
        let mut rollback = Rollback::default();
        rollback.record_missing(&destination);

        let extracted = extract(
            &mut archive,
            &root,
            &destination,
            &entries,
            "race.zip",
            &mut rollback,
        )
        .map_err(|error| rollback.undo(error, &root));

        assert_eq!(
            evaluation(extracted),
            "path escapes the file root: 'dest/out'"
        );
        assert!(
            !destination.join("ok.txt").exists(),
            "the entry written before the refusal survived"
        );
        assert!(
            !outside.join("new.txt").exists(),
            "the refused entry was written outside the root"
        );
        assert!(
            destination.is_dir(),
            "the rollback removed a directory it found"
        );
    }
}

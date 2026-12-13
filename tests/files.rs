//! Checks of the three file tools through the binary.
//!
//! Every case is offline and confined to a temporary root, so the suite never
//! writes inside the repository: the read-only proof runs against the committed
//! `tests/fixtures/workspace`, and every extraction gets its own `KENNEL_FILE_ROOT`.
//! The cap cases assert two things each — the named error *and* that nothing was
//! written — because a guard that refused after the first file would still have
//! changed the root.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

/// The repository root: the binary's tests run from here so the committed
/// fixture paths are the proof paths.
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Runs `kennel` with the repository as its working directory and, when given,
/// `KENNEL_FILE_ROOT` pointing at `root`. The variable is always cleared first,
/// so a value in the outer environment cannot decide a test's root.
fn kennel(root: Option<&Path>, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .args(args)
        .current_dir(repo_root())
        .env_remove("KENNEL_FILE_ROOT");

    if let Some(root) = root {
        command.env("KENNEL_FILE_ROOT", root);
    }

    command.output().expect("failed to run the kennel binary")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is not UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

/// A temporary root, canonicalized. On macOS the temp directory is reached
/// through `/var`, a symlink to `/private/var`, so an uncanonical root would
/// disagree with every path the tools resolve.
fn rooted() -> (TempDir, PathBuf) {
    let directory = tempfile::tempdir().expect("the test creates a temp directory");
    let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");

    (directory, root)
}

/// Writes a zip archive with the entries given, in that order. A name ending in
/// `/` is a directory entry, written as one rather than as an empty file.
fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let file = fs::File::create(path).expect("the test creates the archive");
    let mut writer = ZipWriter::new(file);

    for (name, bytes) in entries {
        if name.ends_with('/') {
            writer
                .add_directory(*name, SimpleFileOptions::default())
                .expect("the test starts a directory entry");
            continue;
        }

        writer
            .start_file(
                *name,
                SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
            )
            .expect("the test starts an entry");
        writer.write_all(bytes).expect("the test writes an entry");
    }

    writer.finish().expect("the test finishes the archive");
}

/// Rewrites one entry's declared uncompressed size in the archive's central
/// directory, leaving the stored bytes alone: the `zip` crate writes a truthful
/// header, so an archive that understates an entry has to be doctored after the
/// fact. `ZipArchive` bounds an entry's output by this field, so the doctored
/// entry is the one that fails half way through a read.
fn understate_declared_size(path: &Path, name: &str, declared: u32) {
    let mut bytes = fs::read(path).expect("the test reads the archive back");

    // The end-of-central-directory record is the last 22 bytes — the writer
    // gives the archive no comment — and its central-directory offset field,
    // 16 bytes in, points at the first central-directory header.
    let end = bytes.len() - 22;
    assert_eq!(
        &bytes[end..end + 4],
        b"PK\x05\x06",
        "the archive ends with an end-of-central-directory record"
    );
    let mut offset = u32::from_le_bytes(
        bytes[end + 16..end + 20]
            .try_into()
            .expect("the central-directory offset is four bytes"),
    ) as usize;

    while offset + 46 <= bytes.len() {
        assert_eq!(
            &bytes[offset..offset + 4],
            b"PK\x01\x02",
            "central-directory headers run back to back"
        );

        // The fixed header is 46 bytes and the uncompressed size sits 24 bytes
        // into it. The name follows the header, then the extra field and the
        // comment, and the next header follows those.
        let name_length = u16::from_le_bytes([bytes[offset + 28], bytes[offset + 29]]) as usize;
        let extra_length = u16::from_le_bytes([bytes[offset + 30], bytes[offset + 31]]) as usize;
        let comment_length = u16::from_le_bytes([bytes[offset + 32], bytes[offset + 33]]) as usize;
        let start = offset + 46;

        if &bytes[start..start + name_length] == name.as_bytes() {
            bytes[offset + 24..offset + 28].copy_from_slice(&declared.to_le_bytes());
            fs::write(path, &bytes).expect("the test rewrites the archive");
            return;
        }

        offset = start + name_length + extra_length + comment_length;
    }

    panic!("the archive has no central-directory entry named '{name}'");
}

/// The committed fixture archive, copied into `root` under the same relative
/// path, so an extraction test never writes inside the repository.
fn copy_fixture_archive(root: &Path) -> PathBuf {
    let directory = root.join("fixtures/workspace");
    fs::create_dir_all(&directory).expect("the test creates the fixture directory");
    fs::copy(
        repo_root().join("tests/fixtures/workspace/archive.zip"),
        directory.join("archive.zip"),
    )
    .expect("the test copies the fixture archive");

    directory.join("archive.zip")
}

#[test]
fn the_list_files_proof_prints_the_three_fixture_entries() {
    let output = kennel(
        None,
        &[
            "tool",
            "run",
            "list_files",
            "--args",
            r#"{"path":"tests/fixtures/workspace"}"#,
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), "archive.zip\ndata.csv\nnotes.md\n");
    assert_eq!(stderr(&output), "");
}

#[test]
fn the_read_file_proof_numbers_every_line_including_the_blank_one() {
    let output = kennel(
        None,
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"tests/fixtures/workspace/notes.md"}"#,
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        "1  # Notes\n2\n3  The service restarts on deploy.\n"
    );
    assert_eq!(stderr(&output), "");
}

#[test]
fn a_directory_is_listed_with_a_trailing_slash_and_a_symlink_is_listed_but_not_entered() {
    let (_directory, root) = rooted();
    fs::create_dir(root.join("nested")).expect("the test creates a directory");
    fs::write(root.join("notes.md"), "notes\n").expect("the test writes a file");

    #[cfg(unix)]
    {
        let outside = tempfile::tempdir().expect("the test creates a second temp directory");
        std::os::unix::fs::symlink(outside.path(), root.join("linked"))
            .expect("the test creates a directory symlink");
    }

    let output = kennel(
        Some(&root),
        &["tool", "run", "list_files", "--args", r#"{"path":"."}"#],
    );

    assert!(output.status.success(), "exit: {}", output.status);

    let expected = if cfg!(unix) {
        "linked\nnested/\nnotes.md\n"
    } else {
        "nested/\nnotes.md\n"
    };

    assert_eq!(stdout(&output), expected);
}

#[test]
fn a_file_path_is_not_a_directory() {
    let output = kennel(
        None,
        &[
            "tool",
            "run",
            "list_files",
            "--args",
            r#"{"path":"tests/fixtures/workspace/notes.md"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: not a directory: 'tests/fixtures/workspace/notes.md'\n"
    );
}

#[test]
fn a_directory_is_not_a_file() {
    let output = kennel(
        None,
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"tests/fixtures/workspace"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(
        stderr(&output),
        "error: not a file: 'tests/fixtures/workspace'\n"
    );
}

#[test]
fn unicode_lines_keep_consecutive_numbering() {
    let (_directory, root) = rooted();
    let lines = [
        "café",
        "naïve",
        "日本語",
        "emoji 🙂",
        "Ünïcodé",
        "γ",
        "Привет",
        "한국어",
        "ε",
        "z",
    ];
    fs::write(root.join("unicode.txt"), format!("{}\n", lines.join("\n")))
        .expect("the test writes the file");

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"unicode.txt"}"#,
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(
        stdout(&output),
        " 1  café\n 2  naïve\n 3  日本語\n 4  emoji 🙂\n 5  Ünïcodé\n 6  γ\n 7  Привет\n 8  한국어\n 9  ε\n10  z\n"
    );
}

#[test]
fn an_empty_file_prints_nothing() {
    let (_directory, root) = rooted();
    fs::write(root.join("empty.txt"), "").expect("the test writes an empty file");

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"empty.txt"}"#,
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
}

#[test]
fn a_file_over_the_cap_is_a_typed_error_naming_the_limit() {
    let (_directory, root) = rooted();
    fs::write(root.join("large.txt"), vec![b'a'; 1024 * 1024 + 1])
        .expect("the test writes the oversized file");

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"large.txt"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: file 'large.txt' is 1048577 bytes, over the 1048576-byte limit\n"
    );
}

#[test]
fn a_non_utf8_file_is_a_named_error() {
    let (_directory, root) = rooted();
    fs::write(root.join("binary.dat"), [0xffu8, 0xfe, 0x00]).expect("the test writes the file");

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"binary.dat"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(stderr(&output), "error: 'binary.dat' is not valid UTF-8\n");
}

#[test]
fn a_traversal_path_is_refused() {
    let (_directory, root) = rooted();
    fs::write(root.join("notes.md"), "notes\n").expect("the test writes a file");

    for path in ["../secret", "a/../../secret"] {
        let args = format!(r#"{{"path":"{path}"}}"#);
        let output = kennel(Some(&root), &["tool", "run", "read_file", "--args", &args]);

        assert_eq!(output.status.code(), Some(1), "path {path:?}");
        assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
        assert_eq!(
            stderr(&output),
            format!("error: path must not contain '..': '{path}'\n")
        );
    }
}

#[test]
fn an_absolute_path_is_refused() {
    let (_directory, root) = rooted();

    for path in ["/etc/passwd", "/"] {
        let args = format!(r#"{{"path":"{path}"}}"#);
        let output = kennel(Some(&root), &["tool", "run", "read_file", "--args", &args]);

        assert_eq!(output.status.code(), Some(1), "path {path:?}");
        assert_eq!(
            stderr(&output),
            format!("error: path must be relative to the file root: '{path}'\n")
        );
    }
}

#[cfg(unix)]
#[test]
fn a_symlink_out_of_the_root_is_refused_and_the_file_is_not_read() {
    let (_directory, root) = rooted();
    let outside = tempfile::tempdir().expect("the test creates a second temp directory");
    let outside = fs::canonicalize(outside.path()).expect("the second temp directory resolves");
    fs::write(outside.join("secret.txt"), "secret\n").expect("the test writes the outside file");

    std::os::unix::fs::symlink(outside.join("secret.txt"), root.join("escape"))
        .expect("the test creates a file symlink");
    std::os::unix::fs::symlink(outside.join("."), root.join("escape-dir"))
        .expect("the test creates a directory symlink");

    for path in ["escape", "escape-dir/secret.txt"] {
        let args = format!(r#"{{"path":"{path}"}}"#);
        let output = kennel(Some(&root), &["tool", "run", "read_file", "--args", &args]);

        assert_eq!(output.status.code(), Some(1), "path {path:?}");
        assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
        assert!(
            !stdout(&output).contains("secret"),
            "the outside file was read: {:?}",
            stdout(&output)
        );
        assert_eq!(
            stderr(&output),
            format!("error: path escapes the file root: '{path}'\n")
        );
    }
}

#[test]
fn a_missing_path_is_a_named_error() {
    let (_directory, root) = rooted();

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"notes.md"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(
        stderr(&output),
        "error: no such file or directory: 'notes.md'\n"
    );
}

#[test]
fn a_missing_path_argument_is_invalid_arguments() {
    let (_directory, root) = rooted();

    for name in ["list_files", "read_file", "unzip_file"] {
        let output = kennel(Some(&root), &["tool", "run", name, "--args", "{}"]);

        assert_eq!(output.status.code(), Some(1), "tool {name}");
        assert!(
            stderr(&output).starts_with("error: invalid arguments: "),
            "tool {name}: {:?}",
            stderr(&output)
        );
    }
}

#[test]
fn the_env_override_moves_the_root() {
    let (_directory, root) = rooted();
    let workspace = root.join("fixtures/workspace");
    fs::create_dir_all(&workspace).expect("the test creates the fixture directory");
    fs::write(workspace.join("notes.md"), "rooted\n").expect("the test writes a file");

    let rooted_output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"fixtures/workspace/notes.md"}"#,
        ],
    );

    assert!(
        rooted_output.status.success(),
        "exit: {}",
        rooted_output.status
    );
    assert_eq!(stdout(&rooted_output), "1  rooted\n");

    // The same path from the repository, with no override, has no such file:
    // the root is the current directory, not the repository's test fixtures.
    let plain = kennel(
        None,
        &[
            "tool",
            "run",
            "read_file",
            "--args",
            r#"{"path":"fixtures/workspace/notes.md"}"#,
        ],
    );

    assert_eq!(plain.status.code(), Some(1), "exit: {}", plain.status);
    assert_eq!(
        stderr(&plain),
        "error: no such file or directory: 'fixtures/workspace/notes.md'\n"
    );
}

#[test]
fn the_default_destination_extracts_under_the_root_and_prints_the_relative_path() {
    let (_directory, root) = rooted();
    copy_fixture_archive(&root);

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"fixtures/workspace/archive.zip"}"#,
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), "archive/hello.txt\n");
    assert_eq!(stderr(&output), "");
    assert_eq!(
        fs::read_to_string(root.join("archive/hello.txt")).expect("the extracted file reads"),
        "hello\n"
    );
    assert!(
        !root.join("fixtures/workspace/archive/hello.txt").exists(),
        "the default destination is beside the archive"
    );
}

#[test]
fn an_explicit_destination_extracts_there() {
    let (_directory, root) = rooted();
    copy_fixture_archive(&root);

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"fixtures/workspace/archive.zip","dest":"out/nested"}"#,
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), "out/nested/hello.txt\n");
    assert_eq!(
        fs::read_to_string(root.join("out/nested/hello.txt")).expect("the extracted file reads"),
        "hello\n"
    );
    assert!(
        !root.join("archive").exists(),
        "the default destination was used"
    );
}

#[test]
fn an_archive_with_a_directory_entry_extracts_the_nested_file_and_prints_its_path() {
    let (_directory, root) = rooted();
    write_zip(
        &root.join("nested.zip"),
        &[
            ("sub/", &b""[..]),
            ("sub/deep.txt", b"deep\n"),
            ("top.txt", b"top\n"),
        ],
    );

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"nested.zip","dest":"out1"}"#,
        ],
    );

    assert!(output.status.success(), "exit: {}", output.status);
    assert_eq!(stdout(&output), "out1/sub/deep.txt\nout1/top.txt\n");
    assert_eq!(stderr(&output), "");
    assert_eq!(
        fs::read_to_string(root.join("out1/sub/deep.txt")).expect("the nested file reads"),
        "deep\n"
    );
    assert_eq!(
        fs::read_to_string(root.join("out1/top.txt")).expect("the top-level file reads"),
        "top\n"
    );
}

/// The destination is only created when something will be written into it, so
/// an archive that yields no file must leave the root exactly as it found it.
/// Both shapes count: a valid archive with zero entries, and one whose only
/// entry is a directory.
#[test]
fn an_archive_with_no_file_entries_creates_nothing() {
    let (_directory, root) = rooted();

    write_zip(&root.join("empty.zip"), &[]);
    write_zip(&root.join("only-a-directory.zip"), &[("sub/", &b""[..])]);

    for (name, destination) in [
        ("empty.zip", "empty"),
        ("only-a-directory.zip", "only-a-directory"),
    ] {
        let args = format!(r#"{{"path":"{name}"}}"#);
        let output = kennel(Some(&root), &["tool", "run", "unzip_file", "--args", &args]);

        assert!(
            output.status.success(),
            "archive {name}: exit: {}",
            output.status
        );
        assert!(
            output.stdout.is_empty(),
            "archive {name}: stdout: {:?}",
            stdout(&output)
        );
        assert!(
            !root.join(destination).exists(),
            "archive {name}: the call created a destination for an archive it extracted nothing from"
        );
    }
}

#[test]
fn a_second_extraction_refuses_to_overwrite_and_changes_nothing() {
    let (_directory, root) = rooted();
    copy_fixture_archive(&root);

    let args = r#"{"path":"fixtures/workspace/archive.zip"}"#;
    let first = kennel(Some(&root), &["tool", "run", "unzip_file", "--args", args]);
    assert!(first.status.success(), "exit: {}", first.status);

    fs::write(root.join("archive/hello.txt"), "changed\n")
        .expect("the test edits the extracted file");

    let second = kennel(Some(&root), &["tool", "run", "unzip_file", "--args", args]);

    assert_eq!(second.status.code(), Some(1), "exit: {}", second.status);
    assert!(second.stdout.is_empty(), "stdout: {:?}", stdout(&second));
    assert_eq!(
        stderr(&second),
        "error: refusing to overwrite 'archive/hello.txt'\n"
    );
    assert_eq!(
        fs::read_to_string(root.join("archive/hello.txt")).expect("the edited file reads"),
        "changed\n",
        "the refused extraction rewrote the file"
    );
}

#[test]
fn a_duplicate_entry_target_is_refused_before_anything_is_written() {
    let (_directory, root) = rooted();
    write_zip(
        &root.join("duplicate.zip"),
        &[("hello.txt", b"hello\n"), ("./hello.txt", b"hello\n")],
    );

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"duplicate.zip","dest":"out"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: duplicate entry target 'out/hello.txt': 'hello.txt' and './hello.txt'\n"
    );
    assert!(
        !root.join("out").exists(),
        "the refused extraction created the destination"
    );
}

#[test]
fn a_zip_slip_entry_is_refused_and_nothing_is_written_outside() {
    let (_directory, root) = rooted();
    let outside = root
        .parent()
        .expect("the temp root has a parent")
        .join("kennel-zip-slip-evil.txt");
    let _ = fs::remove_file(&outside);

    write_zip(
        &root.join("sneaky.zip"),
        &[("../kennel-zip-slip-evil.txt", b"evil\n")],
    );

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"sneaky.zip"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: entry '../kennel-zip-slip-evil.txt' escapes the destination\n"
    );
    assert!(
        !outside.exists(),
        "the entry was written outside the root: {}",
        outside.display()
    );
    assert!(
        !root.join("sneaky").exists(),
        "the destination was created before the name check"
    );
}

#[test]
fn an_absolute_entry_name_is_refused() {
    let (_directory, root) = rooted();
    write_zip(&root.join("sneaky.zip"), &[("/tmp/evil.txt", b"evil\n")]);

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"sneaky.zip"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(
        stderr(&output),
        "error: entry '/tmp/evil.txt' escapes the destination\n"
    );
    assert!(!root.join("sneaky").exists(), "the destination was created");
}

#[cfg(unix)]
#[test]
fn an_entry_through_a_symlinked_destination_directory_is_refused_and_nothing_is_written_outside() {
    let (_directory, root) = rooted();
    let outside = tempfile::tempdir().expect("the test creates a second temp directory");
    let outside = fs::canonicalize(outside.path()).expect("the second temp directory resolves");

    // The destination exists and one of its directories is a link out of the
    // root: the entry name is valid and the target does not exist, so only the
    // canonical proof of the deepest existing ancestor can refuse this.
    fs::create_dir(root.join("dest")).expect("the test creates the destination");
    std::os::unix::fs::symlink(&outside, root.join("dest/out"))
        .expect("the test creates a directory symlink");

    write_zip(&root.join("escape.zip"), &[("out/new.txt", b"escape\n")]);

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"escape.zip","dest":"dest"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: path escapes the file root: 'out/new.txt'\n"
    );
    assert!(
        !outside.join("new.txt").exists(),
        "the entry was written outside the root: {}",
        outside.join("new.txt").display()
    );

    let mut names: Vec<String> = fs::read_dir(root.join("dest"))
        .expect("the destination reads")
        .map(|entry| {
            entry
                .expect("the destination entry reads")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    assert_eq!(
        names,
        ["out"],
        "the refused extraction wrote under the root"
    );
}

#[test]
fn an_archive_over_the_entry_cap_is_refused_before_anything_is_written() {
    let (_directory, root) = rooted();
    let names: Vec<String> = (0..101).map(|index| format!("file-{index}.txt")).collect();
    let entries: Vec<(&str, &[u8])> = names.iter().map(|name| (name.as_str(), &b""[..])).collect();
    write_zip(&root.join("many.zip"), &entries);

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"many.zip"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));
    assert_eq!(
        stderr(&output),
        "error: archive 'many.zip' has 101 entries, over the 100-entry limit\n"
    );
    assert!(!root.join("many").exists(), "the destination was created");
}

#[test]
fn an_entry_over_the_cap_is_refused_before_anything_is_written() {
    let (_directory, root) = rooted();
    let big = vec![b'a'; 1024 * 1024 + 1];
    write_zip(
        &root.join("bomb.zip"),
        &[("hello.txt", b"hello\n"), ("big.txt", &big)],
    );

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"bomb.zip"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(
        stderr(&output),
        "error: entry 'big.txt' declares 1048577 bytes, over the 1048576-byte limit\n"
    );
    assert!(
        !root.join("bomb").exists(),
        "a file was written before the cap"
    );
}

#[test]
fn an_archive_over_the_total_cap_is_refused_before_anything_is_written() {
    let (_directory, root) = rooted();
    let chunk = vec![b'a'; 1024 * 1024];
    let names: Vec<String> = (0..11).map(|index| format!("part-{index}.bin")).collect();
    let entries: Vec<(&str, &[u8])> = names
        .iter()
        .map(|name| (name.as_str(), chunk.as_slice()))
        .collect();
    write_zip(&root.join("total.zip"), &entries);

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"total.zip"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(
        stderr(&output),
        "error: archive 'total.zip' expands to more than 10485760 bytes\n"
    );
    assert!(
        !root.join("total").exists(),
        "a file was written before the cap"
    );
}

/// A two-entry archive whose second entry understates its own size: it clears
/// every pass-one check and then fails half way through pass two, after the
/// first entry — and its directory — are already on disk.
fn write_understating_archive(path: &Path) {
    let actual = vec![b'a'; 1024 * 1024];
    write_zip(
        path,
        &[("sub/deep.txt", b"deep\n"), ("second.txt", &actual)],
    );
    understate_declared_size(path, "second.txt", 4);
}

#[test]
fn a_failure_after_the_first_entry_was_written_rolls_the_call_back() {
    let (_directory, root) = rooted();
    let destination = root.join("out1");
    fs::create_dir(&destination).expect("the test creates the destination");
    fs::write(destination.join("keep.txt"), "keep\n")
        .expect("the test writes a file the call did not make");

    write_understating_archive(&root.join("lying.zip"));

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"lying.zip","dest":"out1"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    // Only the prefix is asserted: the rest of the line is the `zip` crate's
    // wording for a bounded read that hit its declared size, and pinning it
    // would couple this suite to a third-party crate's message.
    assert!(
        stderr(&output).starts_with("error: cannot read entry 'second.txt' of 'lying.zip'"),
        "stderr: {:?}",
        stderr(&output)
    );
    assert!(
        !destination.join("sub/deep.txt").exists(),
        "the entry written before the failure survived"
    );
    assert!(
        !destination.join("sub").exists(),
        "the directory created before the failure survived"
    );

    let mut names: Vec<String> = fs::read_dir(&destination)
        .expect("the destination reads")
        .map(|entry| {
            entry
                .expect("the destination entry reads")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    assert_eq!(
        names,
        ["keep.txt"],
        "the rollback changed what the call found"
    );
    assert_eq!(
        fs::read_to_string(destination.join("keep.txt")).expect("the existing file reads"),
        "keep\n",
        "the rollback rewrote a file the call did not create"
    );
}

#[test]
fn a_failure_mid_extraction_removes_the_destination_the_call_created() {
    let (_directory, root) = rooted();
    write_understating_archive(&root.join("lying.zip"));

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"lying.zip","dest":"out1"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(output.stdout.is_empty(), "stdout: {:?}", stdout(&output));

    // As in the case above, the crate's own wording after the prefix is not
    // kennel's to pin: only the part this tool composes is asserted.
    assert!(
        stderr(&output).starts_with("error: cannot read entry 'second.txt' of 'lying.zip'"),
        "stderr: {:?}",
        stderr(&output)
    );
    assert!(
        !root.join("out1").exists(),
        "the rollback left the destination it created behind"
    );
}

#[test]
fn a_corrupt_archive_is_a_named_error() {
    let (_directory, root) = rooted();
    fs::write(root.join("broken.zip"), "not a zip file\n").expect("the test writes the file");

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"broken.zip"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(
        stderr(&output).starts_with("error: cannot read the archive 'broken.zip': "),
        "stderr: {:?}",
        stderr(&output)
    );
}

#[test]
fn a_missing_archive_is_a_named_error() {
    let (_directory, root) = rooted();

    let output = kennel(
        Some(&root),
        &[
            "tool",
            "run",
            "unzip_file",
            "--args",
            r#"{"path":"gone.zip"}"#,
        ],
    );

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert_eq!(
        stderr(&output),
        "error: no such file or directory: 'gone.zip'\n"
    );
}

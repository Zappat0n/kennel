//! The confinement rule the three file tools share.
//!
//! One root is resolved per call: `KENNEL_FILE_ROOT` when it is set and not
//! empty, else the process's current directory. Every argument path is relative
//! to that root, must not be absolute and must not contain `..`; the resolved
//! path is canonicalized and must still start with the canonical root, so a
//! symlink cannot lift a read out of the tree. The variable is read here and
//! nowhere else, and a tool never picks a root of its own.
//!
//! Nothing here writes on its own: [`ensure_inside`] only proves that the
//! deepest ancestor that exists is inside the root, [`resolve_new`] applies it
//! to a path that does not have to exist yet, and [`create_dir`] is the
//! caller's explicit request to create the directory it already resolved. That
//! split is what lets `unzip_file` check every target before it writes the
//! first one.

use std::env;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use crate::tool::ToolError;

/// The environment variable that moves the file tools' root. Unset or empty
/// means "the current directory"; there is no CLI flag, so a run's root is the
/// same one its tools see.
const ROOT_ENV: &str = "KENNEL_FILE_ROOT";

/// The canonical root for this call.
///
/// Canonicalized per call, not once per process: `kennel tool run` is one call
/// per process, and a root that moved between two calls must be observed, not
/// cached.
pub fn root() -> Result<PathBuf, ToolError> {
    let configured = env::var_os(ROOT_ENV).filter(|value| !value.is_empty());
    let base = match configured {
        Some(value) => PathBuf::from(value),
        None => env::current_dir().map_err(|error| ToolError::Evaluation {
            message: format!("cannot read the current directory: {error}"),
        })?,
    };

    fs::canonicalize(&base).map_err(|error| ToolError::Evaluation {
        message: format!("cannot resolve the file root '{}': {error}", base.display()),
    })
}

/// Resolves a path that must exist, proving it stays inside `root`.
///
/// The lexical rejection comes first so an escape is named as an escape rather
/// than as a missing file: `../secret` is refused even when it does not exist,
/// and `/etc/passwd` is refused before any filesystem call.
pub fn resolve_existing(root: &Path, path: &str) -> Result<PathBuf, ToolError> {
    let candidate = root.join(relative(path)?);

    let resolved = fs::canonicalize(&candidate).map_err(|error| match error.kind() {
        io::ErrorKind::NotFound => ToolError::Evaluation {
            message: format!("no such file or directory: '{path}'"),
        },
        _ => ToolError::Evaluation {
            message: format!("cannot resolve '{path}': {error}"),
        },
    })?;

    contained(root, &resolved, path)?;

    Ok(resolved)
}

/// Proves that `candidate` stays inside `root`, before anything is created or
/// written, by canonicalizing the deepest ancestor that already exists.
///
/// A symlinked directory inside the root that points outside is refused here
/// rather than followed by a later `create_dir_all` or write: the lexical
/// rejection of `..` in [`relative`] cannot see a link, and the canonical proof
/// of the deepest existing ancestor is what a link cannot pass. `requested` is
/// the caller's own name for the path, so the error names what was asked for
/// rather than a resolved absolute path.
pub fn ensure_inside(root: &Path, candidate: &Path, requested: &str) -> Result<(), ToolError> {
    let mut ancestor = candidate;

    while fs::symlink_metadata(ancestor).is_err() {
        ancestor = ancestor.parent().ok_or_else(|| ToolError::Evaluation {
            message: format!("cannot resolve '{requested}'"),
        })?;
    }

    // A validated relative path cannot climb, so this is a debug assertion
    // rather than a runtime check: the canonical proof below is the one a
    // symlink cannot pass.
    debug_assert!(
        ancestor.starts_with(root),
        "a validated relative path stays under the root"
    );

    let canonical = fs::canonicalize(ancestor).map_err(|error| ToolError::Evaluation {
        message: format!("cannot resolve '{requested}': {error}"),
    })?;

    contained(root, &canonical, requested)
}

/// Resolves a path that does not have to exist yet — `unzip_file`'s destination.
///
/// Confinement is checked by [`ensure_inside`] against the deepest ancestor
/// that does exist, before anything is created: a symlinked directory inside
/// the root that points outside is refused here rather than followed by a later
/// `create_dir_all`.
pub fn resolve_new(root: &Path, path: &str) -> Result<PathBuf, ToolError> {
    let candidate = root.join(relative(path)?);

    ensure_inside(root, &candidate, path)?;

    Ok(candidate)
}

/// Creates a directory the caller already resolved with [`resolve_new`] or
/// [`ensure_inside`], then proves the created directory is still inside the
/// root: a symlink can appear between the check and the write, and the proof is
/// what survives that.
pub fn create_dir(root: &Path, dir: &Path) -> Result<(), ToolError> {
    let label = display(root, dir);

    fs::create_dir_all(dir).map_err(|error| ToolError::Evaluation {
        message: format!("cannot create '{label}': {error}"),
    })?;

    let resolved = fs::canonicalize(dir).map_err(|error| ToolError::Evaluation {
        message: format!("cannot resolve '{label}': {error}"),
    })?;

    contained(root, &resolved, &label)
}

/// A path printed the way it was requested: relative to the root, `/`
/// separators, so a proof line carries no machine-specific prefix.
pub fn display(root: &Path, path: &Path) -> String {
    let relative = path.strip_prefix(root).unwrap_or(path);

    if relative.as_os_str().is_empty() {
        return ".".to_owned();
    }

    relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Why a path cannot be used as a path relative to the root.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// The path is blank, or blank after trimming.
    Empty,
    /// The path holds a `..` component.
    Parent,
    /// The path is absolute or carries a Windows prefix.
    Absolute,
}

/// Rejects blank, absolute, prefixed and climbing paths; accepts everything
/// else as a relative path a caller may join onto the root.
///
/// The refusal is a value rather than an error so each caller keeps its own
/// wording: the file tools name the path they were handed, and an archive entry
/// names itself as zip-slip.
pub(super) fn validate_relative(path: &str) -> Result<&Path, Refusal> {
    if path.trim().is_empty() {
        return Err(Refusal::Empty);
    }

    let candidate = Path::new(path);

    for component in candidate.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir => return Err(Refusal::Parent),
            Component::RootDir | Component::Prefix(_) => return Err(Refusal::Absolute),
        }
    }

    Ok(candidate)
}

/// Rejects blank, absolute, prefixed and climbing paths; accepts everything
/// else as a relative path this module may join onto the root.
fn relative(path: &str) -> Result<&Path, ToolError> {
    validate_relative(path).map_err(|refusal| match refusal {
        Refusal::Empty => ToolError::InvalidArguments {
            message: "path cannot be empty".to_owned(),
        },
        Refusal::Parent => ToolError::Evaluation {
            message: format!("path must not contain '..': '{path}'"),
        },
        Refusal::Absolute => ToolError::Evaluation {
            message: format!("path must be relative to the file root: '{path}'"),
        },
    })
}

fn contained(root: &Path, resolved: &Path, requested: &str) -> Result<(), ToolError> {
    if resolved.starts_with(root) {
        return Ok(());
    }

    Err(escapes(requested))
}

fn escapes(requested: &str) -> ToolError {
    ToolError::Evaluation {
        message: format!("path escapes the file root: '{requested}'"),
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

    // Every test canonicalizes its temp path itself: on macOS the temp
    // directory is reached through `/var`, a symlink to `/private/var`, so an
    // uncanonical root would make a containment check fail for the wrong reason.

    #[test]
    fn an_absolute_path_is_refused_before_any_filesystem_call() {
        let root = fs::canonicalize(tempfile::tempdir().expect("temp").path()).expect("resolves");

        assert_eq!(
            evaluation(resolve_existing(&root, "/etc/passwd")),
            "path must be relative to the file root: '/etc/passwd'"
        );
    }

    #[test]
    fn a_parent_component_is_refused_even_when_it_does_not_exist() {
        let root = fs::canonicalize(tempfile::tempdir().expect("temp").path()).expect("resolves");

        assert_eq!(
            evaluation(resolve_existing(&root, "../secret")),
            "path must not contain '..': '../secret'"
        );
        assert_eq!(
            evaluation(resolve_existing(&root, "a/../../secret")),
            "path must not contain '..': 'a/../../secret'"
        );
    }

    #[test]
    fn a_blank_path_is_invalid_arguments() {
        let root = fs::canonicalize(tempfile::tempdir().expect("temp").path()).expect("resolves");

        match resolve_existing(&root, "  ") {
            Err(ToolError::InvalidArguments { message }) => {
                assert_eq!(message, "path cannot be empty");
            }
            other => panic!("expected an invalid-arguments error, got {other:?}"),
        }
    }

    #[test]
    fn a_missing_entry_is_a_named_error_and_the_root_itself_resolves() {
        let directory = tempfile::tempdir().expect("the test creates a temp directory");
        let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");

        assert_eq!(
            evaluation(resolve_existing(&root, "notes.md")),
            "no such file or directory: 'notes.md'"
        );
        assert_eq!(
            resolve_existing(&root, ".").expect("the root is inside itself"),
            root
        );
    }

    #[test]
    fn a_path_inside_the_root_resolves_to_its_canonical_form() {
        let directory = tempfile::tempdir().expect("the test creates a temp directory");
        let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");
        fs::create_dir(root.join("nested")).expect("the test creates a directory");
        fs::write(root.join("nested/notes.md"), "notes\n").expect("the test writes a file");

        assert_eq!(
            resolve_existing(&root, "nested/notes.md").expect("the file is inside the root"),
            root.join("nested/notes.md")
        );
        assert_eq!(
            display(&root, &root.join("nested/notes.md")),
            "nested/notes.md"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_that_leaves_the_root_is_refused() {
        let directory = tempfile::tempdir().expect("the test creates a temp directory");
        let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");
        let outside = tempfile::tempdir().expect("the test creates a second temp directory");
        let secret = fs::canonicalize(outside.path())
            .expect("the second temp directory resolves")
            .join("secret.txt");
        fs::write(&secret, "secret\n").expect("the test writes the outside file");

        std::os::unix::fs::symlink(&secret, root.join("escape"))
            .expect("the test creates a symlink");
        std::os::unix::fs::symlink(outside.path(), root.join("escape-dir"))
            .expect("the test creates a directory symlink");

        assert_eq!(
            evaluation(resolve_existing(&root, "escape")),
            "path escapes the file root: 'escape'"
        );
        assert_eq!(
            evaluation(resolve_new(&root, "escape-dir/nested")),
            "path escapes the file root: 'escape-dir/nested'"
        );
    }

    #[test]
    fn a_new_destination_is_resolved_without_being_created() {
        let directory = tempfile::tempdir().expect("the test creates a temp directory");
        let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");

        let resolved = resolve_new(&root, "archive/nested").expect("a new path under the root");

        assert_eq!(resolved, root.join("archive/nested"));
        assert!(!resolved.exists(), "resolve_new wrote the destination");
    }

    #[cfg(unix)]
    #[test]
    fn a_new_path_through_a_symlinked_ancestor_is_refused() {
        let directory = tempfile::tempdir().expect("the test creates a temp directory");
        let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");
        let outside = tempfile::tempdir().expect("the test creates a second temp directory");
        let outside = fs::canonicalize(outside.path()).expect("the second temp directory resolves");
        fs::create_dir(root.join("dest")).expect("the test creates a directory");
        std::os::unix::fs::symlink(&outside, root.join("dest/out"))
            .expect("the test creates a directory symlink");

        assert_eq!(
            evaluation(ensure_inside(
                &root,
                &root.join("dest/out/new.txt"),
                "out/new.txt"
            )),
            "path escapes the file root: 'out/new.txt'"
        );
        assert!(
            !outside.join("new.txt").exists(),
            "ensure_inside created the file outside the root"
        );
    }

    #[test]
    fn a_wholly_new_path_under_the_root_is_inside() {
        let directory = tempfile::tempdir().expect("the test creates a temp directory");
        let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");
        let candidate = root.join("archive/nested/hello.txt");

        ensure_inside(&root, &candidate, "archive/nested/hello.txt")
            .expect("every ancestor that exists is inside the root");
        assert!(
            !root.join("archive").exists(),
            "ensure_inside wrote a directory"
        );
    }

    #[test]
    fn creating_a_destination_leaves_it_inside_the_root() {
        let directory = tempfile::tempdir().expect("the test creates a temp directory");
        let root = fs::canonicalize(directory.path()).expect("the temp directory resolves");

        let resolved = resolve_new(&root, "archive").expect("a new path under the root");
        create_dir(&root, &resolved).expect("the destination is created");

        assert!(root.join("archive").is_dir());
    }
}

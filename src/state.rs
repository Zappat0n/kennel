//! The CLI's local state file.
//!
//! v0.4's corpus index is the first durable state the binary keeps. It is CLI
//! state, not the platform store (ADR 0003): one SQLite file that holds the
//! corpus, and from v0.5 sessions and memory, but no runs, agents or users.
//!
//! The directory is `$KENNEL_STATE_DIR`, else `$XDG_DATA_HOME/kennel`, else
//! `$HOME/.local/share/kennel`; the variable names a directory, not a file, and
//! the file inside it is always [`STATE_FILE`]. The directory is created on
//! demand, so a fresh machine needs no setup step.

use std::env;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::Connection;

pub const ENV_STATE_DIR: &str = "KENNEL_STATE_DIR";
pub const ENV_XDG_DATA_HOME: &str = "XDG_DATA_HOME";
pub const ENV_HOME: &str = "HOME";
pub const STATE_FILE: &str = "state.sqlite3";

/// How long a writer waits for another process's lock before failing. The CLI
/// is one process, but `busy_timeout` is one of the pragmas ADR 0003 fixes, and
/// a test that opens the same file beside a running command must not fail on a
/// momentary lock.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug)]
pub enum StateError {
    /// Neither the override, `XDG_DATA_HOME` nor `HOME` is set.
    NoHome,
    CreateDir {
        path: PathBuf,
        source: io::Error,
    },
    Open {
        path: PathBuf,
        source: rusqlite::Error,
    },
    Pragma {
        path: PathBuf,
        source: rusqlite::Error,
    },
    Schema {
        path: PathBuf,
        source: rusqlite::Error,
    },
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StateError::NoHome => write!(
                f,
                "cannot locate the state directory: set {ENV_STATE_DIR}, {ENV_XDG_DATA_HOME} or {ENV_HOME}"
            ),
            StateError::CreateDir { path, source } => {
                write!(f, "cannot create {}: {source}", path.display())
            }
            StateError::Open { path, source } => {
                write!(f, "cannot open {}: {source}", path.display())
            }
            StateError::Pragma { path, source } => {
                write!(f, "cannot configure {}: {source}", path.display())
            }
            StateError::Schema { path, source } => {
                write!(f, "cannot initialise {}: {source}", path.display())
            }
        }
    }
}

impl std::error::Error for StateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StateError::NoHome => None,
            StateError::CreateDir { source, .. } => Some(source),
            StateError::Open { source, .. }
            | StateError::Pragma { source, .. }
            | StateError::Schema { source, .. } => Some(source),
        }
    }
}

/// The state directory, without touching the filesystem.
pub fn state_dir() -> Result<PathBuf, StateError> {
    data_dir(
        env::var(ENV_STATE_DIR).ok().as_deref(),
        env::var(ENV_XDG_DATA_HOME).ok().as_deref(),
        env::var(ENV_HOME).ok().as_deref(),
    )
    .ok_or(StateError::NoHome)
}

/// The state file's full path, without touching the filesystem.
pub fn path() -> Result<PathBuf, StateError> {
    state_dir().map(|dir| dir.join(STATE_FILE))
}

/// Opens the state file, creating its directory and its schema when absent.
///
/// Every open applies the pragmas ADR 0003 fixes — the busy timeout first, then
/// WAL, `synchronous=NORMAL` and `foreign_keys=ON` — and then the corpus schema,
/// which is idempotent, and its in-place migration, which adds the embedding
/// columns a v0.4-01 file lacks (ADR 0006). The timeout comes first because the
/// WAL conversion takes an exclusive lock: applied afterwards, a concurrent
/// writer would make the conversion fail immediately instead of waiting.
/// `foreign_keys=ON` is per connection, so it is not a property the file
/// carries; without it `corpus remove` would not cascade.
pub fn open() -> Result<Connection, StateError> {
    let dir = state_dir()?;

    fs::create_dir_all(&dir).map_err(|source| StateError::CreateDir {
        path: dir.clone(),
        source,
    })?;

    let path = dir.join(STATE_FILE);
    let connection = Connection::open(&path).map_err(|source| StateError::Open {
        path: path.clone(),
        source,
    })?;

    connection
        .busy_timeout(BUSY_TIMEOUT)
        .and_then(|()| connection.pragma_update(None, "journal_mode", "WAL"))
        .and_then(|()| connection.pragma_update(None, "synchronous", "NORMAL"))
        .and_then(|()| connection.pragma_update(None, "foreign_keys", "ON"))
        .map_err(|source| StateError::Pragma {
            path: path.clone(),
            source,
        })?;

    crate::rag::store::init(&connection).map_err(|source| StateError::Schema {
        path: path.clone(),
        source,
    })?;

    crate::rag::store::migrate(&connection).map_err(|source| StateError::Schema {
        path: path.clone(),
        source,
    })?;

    Ok(connection)
}

/// Resolves the directory from the three inputs, so the precedence is testable
/// without mutating the process environment.
///
/// `KENNEL_STATE_DIR` is used as given — it names the directory that holds
/// `state.sqlite3`, not the file. `XDG_DATA_HOME` is a base directory, so the
/// app's own name is appended. An empty or whitespace-only value is treated as
/// absent, matching the config layer.
fn data_dir(
    override_dir: Option<&str>,
    xdg_data_home: Option<&str>,
    home: Option<&str>,
) -> Option<PathBuf> {
    if let Some(dir) = non_empty(override_dir) {
        return Some(PathBuf::from(dir));
    }

    if let Some(data_home) = non_empty(xdg_data_home) {
        return Some(Path::new(data_home).join("kennel"));
    }

    non_empty(home).map(|home| Path::new(home).join(".local/share/kennel"))
}

fn non_empty(value: Option<&str>) -> Option<&str> {
    value.filter(|value| !value.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_override_is_the_directory_itself() {
        assert_eq!(
            data_dir(Some("/tmp/kennel-state"), Some("/data"), Some("/home/ada")),
            Some(PathBuf::from("/tmp/kennel-state"))
        );
    }

    #[test]
    fn xdg_appends_the_app_name() {
        assert_eq!(
            data_dir(None, Some("/data"), Some("/home/ada")),
            Some(PathBuf::from("/data/kennel"))
        );
    }

    #[test]
    fn home_is_the_last_fallback() {
        assert_eq!(
            data_dir(None, None, Some("/home/ada")),
            Some(PathBuf::from("/home/ada/.local/share/kennel"))
        );
    }

    #[test]
    fn blank_values_are_absent() {
        assert_eq!(data_dir(Some("  "), None, None), None);
        assert_eq!(data_dir(None, Some(""), Some("")), None);
        assert_eq!(data_dir(None, None, None), None);
    }
}

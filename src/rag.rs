//! Retrieval, first half: ingest and chunking.
//!
//! T-v04-01 builds the pipeline's front: a file or a directory is read as text
//! (or PDF, ADR 0005), split into fixed-size overlapping windows
//! ([`chunk`]) and stored in the CLI state file ([`state::open`]). Embeddings,
//! cosine search and citations arrive at T-v04-02 through T-v04-04, so nothing
//! here knows what a query is.
//!
//! A corpus is identified by its name. Every document is keyed by its path
//! **relative to the corpus root**, so a document ingested from
//! `tests/fixtures/corpus` is `moon.md` and a citation is `moon.md#2`.
//! Re-ingesting a present document replaces its chunks; documents that vanished
//! from a re-scanned directory are left alone, because FR-705 asks for re-ingest
//! and delete, not for a mirror of the directory.

pub mod chunk;
pub mod extract;
pub mod store;

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::string::FromUtf8Error;

use chrono::{SecondsFormat, Utc};
use rusqlite::Connection;

pub use chunk::{ChunkConfig, ChunkConfigError, DEFAULT_OVERLAP, DEFAULT_SIZE, chunk};
pub use store::Listing;

/// What one `corpus add` did, for its one-line report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ingest {
    pub documents: usize,
    pub chunks: usize,
}

/// What one `corpus remove` deleted, as it stood just before the cascade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Removal {
    pub documents: i64,
    pub chunks: i64,
}

#[derive(Debug)]
pub enum RagError {
    Read {
        path: PathBuf,
        source: io::Error,
    },
    Walk {
        path: PathBuf,
        source: io::Error,
    },
    Encoding {
        path: PathBuf,
        source: FromUtf8Error,
    },
    Unsupported {
        path: PathBuf,
    },
    Pdf {
        path: PathBuf,
        message: String,
    },
    NoTextLayer {
        path: PathBuf,
    },
    MissingKnowledgeBase {
        name: String,
    },
    Store {
        source: rusqlite::Error,
    },
}

impl fmt::Display for RagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RagError::Read { path, source } => {
                write!(f, "cannot read {}: {source}", path.display())
            }
            RagError::Walk { path, source } => {
                write!(f, "cannot list {}: {source}", path.display())
            }
            RagError::Encoding { path, source } => {
                write!(f, "{} is not valid UTF-8: {source}", path.display())
            }
            RagError::Unsupported { path } => {
                write!(f, "unsupported file type: {}", path.display())
            }
            RagError::Pdf { path, message } => {
                write!(f, "cannot extract {}: {message}", path.display())
            }
            RagError::NoTextLayer { path } => {
                write!(f, "no text layer in {}", path.display())
            }
            RagError::MissingKnowledgeBase { name } => {
                write!(f, "knowledge base '{name}' does not exist")
            }
            RagError::Store { source } => write!(f, "state file: {source}"),
        }
    }
}

impl std::error::Error for RagError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RagError::Read { source, .. } | RagError::Walk { source, .. } => Some(source),
            RagError::Encoding { source, .. } => Some(source),
            RagError::Unsupported { .. }
            | RagError::Pdf { .. }
            | RagError::NoTextLayer { .. }
            | RagError::MissingKnowledgeBase { .. } => None,
            RagError::Store { source } => Some(source),
        }
    }
}

impl From<rusqlite::Error> for RagError {
    fn from(source: rusqlite::Error) -> Self {
        RagError::Store { source }
    }
}

/// Ingests a file or a directory into the named corpus.
///
/// A directory is walked recursively in sorted order, and unsupported files are
/// skipped rather than failing the whole corpus; symlinked directories are not
/// followed, so a link back up the tree cannot loop. A single file must be a
/// supported type — there is no "the other files were fine" answer for one
/// explicit path — and is stored under its basename.
///
/// Everything is extracted before anything is written: a PDF with no text layer
/// aborts the add, and the corpus is left as it was. Then one transaction writes
/// the knowledge base row, each document row and each cleaned-and-reinserted
/// chunk, so a failed insert cannot leave a half-ingested document.
///
/// PDF extraction swaps the process-wide panic hook around `catch_unwind`, so
/// callers must not ingest from two threads at once; see
/// [`extract::extract`]'s contract.
pub fn add(
    connection: &Connection,
    target: &Path,
    name: &str,
    config: ChunkConfig,
) -> Result<Ingest, RagError> {
    let metadata = fs::metadata(target).map_err(|source| RagError::Read {
        path: target.to_owned(),
        source,
    })?;

    let documents = if metadata.is_dir() {
        collect_directory(target)?
    } else if metadata.is_file() {
        let document = target
            .file_name()
            .map(|filename| filename.to_string_lossy().into_owned())
            .ok_or_else(|| RagError::Unsupported {
                path: target.to_owned(),
            })?;

        vec![(document, extract::extract(target)?)]
    } else {
        return Err(RagError::Unsupported {
            path: target.to_owned(),
        });
    };

    let root = target.to_string_lossy().into_owned();
    let created_at = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    let transaction = connection.unchecked_transaction()?;

    store::upsert_knowledge_base(&transaction, name, &root, &created_at)?;

    let mut chunks = 0;

    for (document, text) in &documents {
        let windows = chunk(text, config);
        let id = store::upsert_document(&transaction, name, document)?;

        store::delete_chunks(&transaction, id)?;

        for (index, window) in windows.iter().enumerate() {
            // Ordinals are 1-based: the first chunk is `document#1`.
            store::insert_chunk(&transaction, id, index as i64 + 1, window)?;
        }

        chunks += windows.len();
    }

    transaction.commit()?;

    Ok(Ingest {
        documents: documents.len(),
        chunks,
    })
}

/// Every knowledge base, sorted by name.
pub fn list(connection: &Connection) -> Result<Vec<Listing>, RagError> {
    Ok(store::list(connection)?)
}

/// Deletes a knowledge base and returns its document and chunk counts as they
/// were just before the cascade.
pub fn remove(connection: &Connection, name: &str) -> Result<Removal, RagError> {
    let (documents, chunks) = store::counts(connection, name)?;

    if !store::remove(connection, name)? {
        return Err(RagError::MissingKnowledgeBase {
            name: name.to_owned(),
        });
    }

    Ok(Removal { documents, chunks })
}

/// Reads and extracts every supported file under `root`, returning each
/// document's relative path and text in sorted order.
fn collect_directory(root: &Path) -> Result<Vec<(String, String)>, RagError> {
    let mut files = Vec::new();

    walk(root, root, &mut files)?;
    files.sort_by(|left, right| left.0.cmp(&right.0));

    let mut documents = Vec::with_capacity(files.len());

    for (relative, path) in files {
        documents.push((relative, extract::extract(&path)?));
    }

    Ok(documents)
}

/// Depth-first walk in sorted order. Only regular files with a supported
/// extension are collected. A symlinked file is read like the file itself; a
/// symlinked directory is never entered, which is what keeps a link back up the
/// tree from looping.
fn walk(root: &Path, directory: &Path, files: &mut Vec<(String, PathBuf)>) -> Result<(), RagError> {
    let entries = fs::read_dir(directory).map_err(|source| RagError::Walk {
        path: directory.to_owned(),
        source,
    })?;

    let mut entries = entries
        .collect::<Result<Vec<_>, io::Error>>()
        .map_err(|source| RagError::Walk {
            path: directory.to_owned(),
            source,
        })?;

    entries.sort_by_key(|entry| entry.file_name());

    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type().map_err(|source| RagError::Walk {
            path: path.clone(),
            source,
        })?;

        if file_type.is_symlink() {
            let links_to_file = fs::metadata(&path).is_ok_and(|metadata| metadata.is_file());

            if links_to_file && extract::is_supported(&path) {
                collect(root, &path, files);
            }

            continue;
        }

        if file_type.is_dir() {
            walk(root, &path, files)?;
        } else if file_type.is_file() && extract::is_supported(&path) {
            collect(root, &path, files);
        }
    }

    Ok(())
}

/// Records one file under its path relative to the corpus root.
fn collect(root: &Path, path: &Path, files: &mut Vec<(String, PathBuf)>) {
    let relative = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned();

    files.push((relative, path.to_owned()));
}

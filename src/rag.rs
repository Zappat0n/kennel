//! Retrieval: ingest, chunk, embed and search a corpus.
//!
//! T-v04-01 built the pipeline's front: a file or a directory is read as text
//! (or PDF, ADR 0005), split into fixed-size overlapping windows ([`chunk`]) and
//! stored in the CLI state file ([`state::open`]). T-v04-02 adds the vectors:
//! [`add`] embeds every window through [`embed`] and stores the vector beside the
//! chunk, and [`search`] embeds one query and ranks the corpus by cosine. The
//! keyword fallback of FR-703 is T-v04-03, and the agent-facing `search_knowledge`
//! tool is T-v04-04.
//!
//! A corpus is identified by its name. Every document is keyed by its path
//! **relative to the corpus root**, so a document ingested from
//! `tests/fixtures/corpus` is `moon.md` and a citation is `moon.md#2`.
//! Re-ingesting a present document replaces its chunks; documents that vanished
//! from a re-scanned directory are left alone, because FR-705 asks for re-ingest
//! and delete, not for a mirror of the directory.
//!
//! A knowledge base pins one embedding model and one vector length (ADR 0006), so
//! a corpus cannot be half-embedded by two models whose scores would not be
//! comparable.

pub mod chunk;
pub mod embed;
pub mod extract;
pub mod search;
pub mod store;

use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::string::FromUtf8Error;

use chrono::{SecondsFormat, Utc};
use rusqlite::Connection;

pub use chunk::{ChunkConfig, ChunkConfigError, DEFAULT_OVERLAP, DEFAULT_SIZE, chunk};
pub use embed::Embedder;
pub use search::{DEFAULT_K, DEFAULT_MIN_SCORE, Hit, SNIPPET_CHARS, search};
pub use store::{EmbeddingTarget, Listing, embedding_target, has_embedded_chunks};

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
    /// The embedding request never reached a response: a refused connection, a
    /// timeout, a body that could not be read.
    EmbeddingTransport {
        message: String,
    },
    /// The provider answered with a non-2xx status. The body is flattened and
    /// capped; it never carries the key.
    EmbeddingStatus {
        status: u16,
        body: String,
    },
    /// The body was not the JSON `{ "data": [{ "index", "embedding" }] }` shape.
    EmbeddingMalformed {
        message: String,
    },
    /// The body was JSON, but not one vector per input.
    EmbeddingShape {
        message: String,
    },
    /// The knowledge base was embedded with another model, and two models'
    /// vectors are not comparable.
    EmbeddingModelMismatch {
        name: String,
        stored: String,
        requested: String,
    },
    /// The knowledge base stores vectors of another length, which is the same
    /// problem as another model and has the same answer.
    EmbeddingDimensionsMismatch {
        name: String,
        stored: i64,
        produced: usize,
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
            RagError::EmbeddingTransport { message } => {
                write!(f, "embedding request failed: {message}")
            }
            RagError::EmbeddingStatus { status, body } => {
                write!(f, "embedding provider returned status {status}: {body}")
            }
            RagError::EmbeddingMalformed { message } => {
                write!(f, "malformed embedding response: {message}")
            }
            RagError::EmbeddingShape { message } => {
                write!(
                    f,
                    "embedding response does not match the request: {message}"
                )
            }
            RagError::EmbeddingModelMismatch {
                name,
                stored,
                requested,
            } => write!(
                f,
                "knowledge base '{name}' uses embedding model '{stored}', not '{requested}'; \
                 remove it with 'corpus remove {name}' to switch models"
            ),
            RagError::EmbeddingDimensionsMismatch {
                name,
                stored,
                produced,
            } => write!(
                f,
                "knowledge base '{name}' stores {stored}-dimensional vectors, but this model \
                 produced {produced}; remove it with 'corpus remove {name}' to switch models"
            ),
        }
    }
}

impl std::error::Error for RagError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RagError::Read { source, .. } | RagError::Walk { source, .. } => Some(source),
            RagError::Encoding { source, .. } => Some(source),
            RagError::Store { source } => Some(source),
            RagError::Unsupported { .. }
            | RagError::Pdf { .. }
            | RagError::NoTextLayer { .. }
            | RagError::MissingKnowledgeBase { .. }
            | RagError::EmbeddingTransport { .. }
            | RagError::EmbeddingStatus { .. }
            | RagError::EmbeddingMalformed { .. }
            | RagError::EmbeddingShape { .. }
            | RagError::EmbeddingModelMismatch { .. }
            | RagError::EmbeddingDimensionsMismatch { .. } => None,
        }
    }
}

impl From<rusqlite::Error> for RagError {
    fn from(source: rusqlite::Error) -> Self {
        RagError::Store { source }
    }
}

/// Ingests a file or a directory into the named corpus and embeds every chunk.
///
/// A directory is walked recursively in sorted order, and unsupported files are
/// skipped rather than failing the whole corpus; symlinked directories are not
/// followed, so a link back up the tree cannot loop. A single file must be a
/// supported type — there is no "the other files were fine" answer for one
/// explicit path — and is stored under its basename.
///
/// Everything is extracted and embedded before anything is written: a PDF with no
/// text layer aborts the add, and so does an embedding failure, so the corpus is
/// left as it was. Then one transaction writes the knowledge base row, each
/// document row and each cleaned-and-reinserted chunk with its vector, so a
/// failed insert cannot leave a half-ingested document.
///
/// An existing knowledge base is pinned to the model it was ingested with
/// (ADR 0006): a caller whose [`Embedder::model`] differs is refused before any
/// file is read or any embedding call made, because two models' vectors are not
/// comparable. The produced vector length is checked against the stored
/// `dimensions` for the same reason, but only once the provider has answered.
///
/// PDF extraction swaps the process-wide panic hook around `catch_unwind`, so
/// callers must not ingest from two threads at once; see
/// [`extract::extract`]'s contract.
pub fn add(
    connection: &Connection,
    embedder: &Embedder,
    target: &Path,
    name: &str,
    config: ChunkConfig,
) -> Result<Ingest, RagError> {
    // One indexed read, so a refused caller pays nothing for the corpus it cannot
    // add to — not a directory walk and not a PDF extraction.
    let existing = store::embedding_target(connection, name)?;
    let stored_dimensions = existing.as_ref().and_then(|target| target.dimensions);

    // The stored model wins over the caller's. A row from v0.4-01 has no model
    // yet, so it adopts the caller's without a mismatch.
    if let Some(stored) = existing
        .as_ref()
        .and_then(|target| target.model.as_deref())
        .filter(|stored| *stored != embedder.model())
    {
        return Err(RagError::EmbeddingModelMismatch {
            name: name.to_owned(),
            stored: stored.to_owned(),
            requested: embedder.model().to_owned(),
        });
    }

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

    let mut planned = Vec::with_capacity(documents.len());

    for (document, text) in &documents {
        planned.push((document, chunk(text, config)));
    }

    // The inputs borrow the chunks `planned` already owns, so the corpus is held
    // once during the embedding call rather than twice.
    let texts: Vec<&str> = planned
        .iter()
        .flat_map(|(_, windows)| windows.iter().map(String::as_str))
        .collect();

    let vectors = embedder.embed(&texts)?;

    // `parse` has refused a ragged response, so every vector has the length of the
    // first one: pinning `dimensions` from that first vector describes them all.
    let produced = vectors.first().map(Vec::len);

    if let (Some(stored), Some(produced)) = (stored_dimensions, produced)
        && stored != produced as i64
    {
        return Err(RagError::EmbeddingDimensionsMismatch {
            name: name.to_owned(),
            stored,
            produced,
        });
    }

    // A corpus of empty documents produces no vector to measure; the stored
    // length, if any, is the honest one to keep.
    let dimensions = produced
        .map(|produced| produced as i64)
        .or(stored_dimensions);

    let root = target.to_string_lossy().into_owned();
    let created_at = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    let transaction = connection.unchecked_transaction()?;

    store::upsert_knowledge_base(
        &transaction,
        name,
        &root,
        &created_at,
        embedder.model(),
        dimensions,
    )?;

    let mut chunks = 0;
    let mut vectors = vectors.into_iter();

    for (document, windows) in &planned {
        let id = store::upsert_document(&transaction, name, document)?;

        store::delete_chunks(&transaction, id)?;

        for (index, window) in windows.iter().enumerate() {
            // Ordinals are 1-based: the first chunk is `document#1`. `embed`
            // answers one vector per input, so the iterator is in the same order
            // as the windows; a missing vector would store `NULL`, which search
            // skips rather than mis-scores.
            store::insert_chunk(
                &transaction,
                id,
                index as i64 + 1,
                window,
                vectors.next().as_deref(),
            )?;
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

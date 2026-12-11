//! The corpus tables in the CLI state file.
//!
//! Three tables, keyed by the knowledge base's name: a corpus, the documents in
//! it, and each document's chunks. Documents are keyed by their path **relative
//! to the corpus root**, so a citation is `moon.md#2` and not a machine-specific
//! absolute path. The schema is created idempotently by [`init`], which
//! [`crate::state::open`] calls on every open.
//!
//! Deleting a knowledge base cascades to its documents and their chunks, which
//! is why every connection sets `foreign_keys=ON` (ADR 0003).

use rusqlite::{Connection, params};

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS knowledge_bases (
    name TEXT PRIMARY KEY,
    root TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kb TEXT NOT NULL REFERENCES knowledge_bases(name) ON DELETE CASCADE,
    path TEXT NOT NULL,
    UNIQUE(kb, path)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    UNIQUE(document_id, ordinal)
);
";

/// One row of `corpus list`: the knowledge base, where it was ingested from and
/// how much it holds now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listing {
    pub name: String,
    pub root: String,
    pub documents: i64,
    pub chunks: i64,
}

pub fn init(connection: &Connection) -> rusqlite::Result<()> {
    connection.execute_batch(SCHEMA)
}

/// Creates the knowledge base, or points an existing one at the new root. The
/// creation time is not rewritten: the row is the same knowledge base.
pub fn upsert_knowledge_base(
    connection: &Connection,
    name: &str,
    root: &str,
    created_at: &str,
) -> rusqlite::Result<()> {
    connection.execute(
        "INSERT INTO knowledge_bases (name, root, created_at)
         VALUES (?1, ?2, ?3)
         ON CONFLICT(name) DO UPDATE SET root = excluded.root",
        params![name, root, created_at],
    )?;

    Ok(())
}

/// Returns the document's id, creating the row on first ingest. A re-ingest of
/// the same path keeps the same document row and replaces only its chunks.
pub fn upsert_document(
    connection: &Connection,
    knowledge_base: &str,
    path: &str,
) -> rusqlite::Result<i64> {
    connection.query_row(
        "INSERT INTO documents (kb, path) VALUES (?1, ?2)
         ON CONFLICT(kb, path) DO UPDATE SET path = excluded.path
         RETURNING id",
        params![knowledge_base, path],
        |row| row.get(0),
    )
}

pub fn delete_chunks(connection: &Connection, document_id: i64) -> rusqlite::Result<()> {
    connection.execute(
        "DELETE FROM chunks WHERE document_id = ?1",
        params![document_id],
    )?;

    Ok(())
}

/// Inserts one chunk. `ordinal` is 1-based, so the first chunk of a document is
/// cited as `moon.md#1`.
pub fn insert_chunk(
    connection: &Connection,
    document_id: i64,
    ordinal: i64,
    text: &str,
) -> rusqlite::Result<()> {
    connection.execute(
        "INSERT INTO chunks (document_id, ordinal, text) VALUES (?1, ?2, ?3)",
        params![document_id, ordinal, text],
    )?;

    Ok(())
}

/// Every knowledge base, by name, with its current document and chunk counts.
pub fn list(connection: &Connection) -> rusqlite::Result<Vec<Listing>> {
    let mut statement = connection.prepare(
        "SELECT kb.name,
                kb.root,
                (SELECT COUNT(*) FROM documents d WHERE d.kb = kb.name),
                (SELECT COUNT(*) FROM chunks c
                   JOIN documents d ON c.document_id = d.id
                  WHERE d.kb = kb.name)
           FROM knowledge_bases kb
          ORDER BY kb.name",
    )?;

    let rows = statement.query_map([], |row| {
        Ok(Listing {
            name: row.get(0)?,
            root: row.get(1)?,
            documents: row.get(2)?,
            chunks: row.get(3)?,
        })
    })?;

    rows.collect()
}

/// The knowledge base's current document and chunk counts.
pub fn counts(connection: &Connection, name: &str) -> rusqlite::Result<(i64, i64)> {
    connection.query_row(
        "SELECT (SELECT COUNT(*) FROM documents WHERE kb = ?1),
                (SELECT COUNT(*) FROM chunks c
                   JOIN documents d ON c.document_id = d.id
                  WHERE d.kb = ?1)",
        params![name],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )
}

/// Deletes the knowledge base, letting the foreign keys take its documents and
/// their chunks. Returns whether a row was there.
pub fn remove(connection: &Connection, name: &str) -> rusqlite::Result<bool> {
    let deleted =
        connection.execute("DELETE FROM knowledge_bases WHERE name = ?1", params![name])?;

    Ok(deleted > 0)
}

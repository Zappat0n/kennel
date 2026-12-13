//! The corpus tables in the CLI state file.
//!
//! Three tables, keyed by the knowledge base's name: a corpus, the documents in
//! it, and each document's chunks. Documents are keyed by their path **relative
//! to the corpus root**, so a citation is `moon.md#2` and not a machine-specific
//! absolute path. The schema is created idempotently by [`init`], which
//! [`crate::state::open`] calls on every open, and [`migrate`] then adds the
//! embedding columns a v0.4-01 file lacks (ADR 0006).
//!
//! Deleting a knowledge base cascades to its documents and their chunks, which
//! is why every connection sets `foreign_keys=ON` (ADR 0003).
//!
//! A chunk's vector is a little-endian `f32` blob and its length is the
//! knowledge base's `dimensions`; a chunk with no vector has `NULL` and is not
//! searchable until the corpus is added again (ADR 0006).

use rusqlite::{Connection, OptionalExtension, params};

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS knowledge_bases (
    name TEXT PRIMARY KEY,
    root TEXT NOT NULL,
    created_at TEXT NOT NULL,
    embedding_model TEXT,
    dimensions INTEGER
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
    embedding BLOB,
    UNIQUE(document_id, ordinal)
);
";

/// Columns the v0.4-01 schema does not have, with the type they are added as.
///
/// All three are nullable: a row written before embeddings existed has no vector
/// and no model, and a `NULL` says that plainly. The migration is
/// `ALTER TABLE … ADD COLUMN` only — no rebuild, no copy, no refusal — so an
/// existing state file keeps every row it had (ADR 0006).
const ADDED_COLUMNS: &[(&str, &str, &str)] = &[
    ("chunks", "embedding", "BLOB"),
    ("knowledge_bases", "embedding_model", "TEXT"),
    ("knowledge_bases", "dimensions", "INTEGER"),
];

/// One row of `corpus list`: the knowledge base, where it was ingested from and
/// how much it holds now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listing {
    pub name: String,
    pub root: String,
    pub documents: i64,
    pub chunks: i64,
}

/// The embedding state a knowledge base pins: the model every vector in it was
/// produced by, and the length of those vectors. Both are `None` for a corpus
/// ingested before v0.4-02.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingTarget {
    pub model: Option<String>,
    pub dimensions: Option<i64>,
}

/// One searchable chunk: its citation and its stored vector.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredChunk {
    pub document: String,
    pub ordinal: i64,
    pub text: String,
    /// The vector as stored, little-endian `f32` bytes. `chunks_with_embeddings`
    /// only returns rows where it is present.
    pub embedding: Vec<u8>,
}

/// One chunk's citation and text, without its vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextChunk {
    pub document: String,
    pub ordinal: i64,
    pub text: String,
}

pub fn init(connection: &Connection) -> rusqlite::Result<()> {
    connection.execute_batch(SCHEMA)
}

/// Adds every column a pre-embedding file is missing, in place.
///
/// `init` creates the tables if they are absent; this then reads each table's
/// actual columns and adds only what is not there, so it runs on every open and
/// is idempotent. Nothing is dropped and no row is rewritten, which is what lets
/// a v0.4-01 file keep its chunks — with `NULL` vectors, so they are skipped by
/// search until the corpus is added again.
pub fn migrate(connection: &Connection) -> rusqlite::Result<()> {
    for (table, column, kind) in ADDED_COLUMNS {
        if !has_column(connection, table, column)? {
            connection.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} {kind}"))?;
        }
    }

    Ok(())
}

fn has_column(connection: &Connection, table: &str, column: &str) -> rusqlite::Result<bool> {
    let mut statement = connection.prepare(&format!("PRAGMA table_info({table})"))?;
    let mut rows = statement.query([])?;

    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;

        if name == column {
            return Ok(true);
        }
    }

    Ok(false)
}

/// A vector as the bytes stored in `chunks.embedding`.
pub fn encode_vector(vector: &[f32]) -> Vec<u8> {
    vector
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The inverse of [`encode_vector`]. A blob whose length is not a multiple of
/// four decodes to the whole values it holds, and the shorter vector is then
/// skipped by its length check rather than read out of bounds.
pub fn decode_vector(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// Creates the knowledge base, or points an existing one at the new root. The
/// creation time is not rewritten: the row is the same knowledge base. The
/// embedding model and dimensions are rewritten because `rag::add` has already
/// refused a caller whose model or vector length differs from these.
pub fn upsert_knowledge_base(
    connection: &Connection,
    name: &str,
    root: &str,
    created_at: &str,
    embedding_model: &str,
    dimensions: Option<i64>,
) -> rusqlite::Result<()> {
    connection.execute(
        "INSERT INTO knowledge_bases (name, root, created_at, embedding_model, dimensions)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT(name) DO UPDATE SET root = excluded.root,
                                        embedding_model = excluded.embedding_model,
                                        dimensions = excluded.dimensions",
        params![name, root, created_at, embedding_model, dimensions],
    )?;

    Ok(())
}

/// The model and vector length a knowledge base was ingested with, or `None`
/// when the knowledge base itself does not exist.
pub fn embedding_target(
    connection: &Connection,
    name: &str,
) -> rusqlite::Result<Option<EmbeddingTarget>> {
    connection
        .query_row(
            "SELECT embedding_model, dimensions FROM knowledge_bases WHERE name = ?1",
            params![name],
            |row| {
                Ok(EmbeddingTarget {
                    model: row.get(0)?,
                    dimensions: row.get(1)?,
                })
            },
        )
        .optional()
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
/// cited as `moon.md#1`. A `None` vector is stored as `NULL`: a chunk whose
/// embedding call did not include it stays in the corpus, unsearchable.
pub fn insert_chunk(
    connection: &Connection,
    document_id: i64,
    ordinal: i64,
    text: &str,
    embedding: Option<&[f32]>,
) -> rusqlite::Result<()> {
    let blob = embedding.map(encode_vector);

    connection.execute(
        "INSERT INTO chunks (document_id, ordinal, text, embedding) VALUES (?1, ?2, ?3, ?4)",
        params![document_id, ordinal, text, blob],
    )?;

    Ok(())
}

/// The full stored text of one chunk, or `None` when the corpus holds no such row.
///
/// The search paths answer with a snippet, which is all one terminal line wants; a
/// tool that hands the model evidence needs the whole chunk so it can centre its
/// own snippet on the term the query matched. This is that read — one indexed row,
/// no schema change.
pub fn chunk_text(
    connection: &Connection,
    knowledge_base: &str,
    document: &str,
    ordinal: i64,
) -> rusqlite::Result<Option<String>> {
    connection
        .query_row(
            "SELECT c.text
               FROM chunks c
               JOIN documents d ON c.document_id = d.id
              WHERE d.kb = ?1 AND d.path = ?2 AND c.ordinal = ?3",
            params![knowledge_base, document, ordinal],
            |row| row.get(0),
        )
        .optional()
}

/// Whether the knowledge base holds at least one chunk with a vector.
///
/// `search` asks this before it embeds the query: a corpus that was never
/// embedded, or one whose documents are all empty, has nothing to score, and
/// spending a provider call to learn that is a cost with no answer.
pub fn has_embedded_chunks(
    connection: &Connection,
    knowledge_base: &str,
) -> rusqlite::Result<bool> {
    connection.query_row(
        "SELECT EXISTS (
            SELECT 1
              FROM chunks c
              JOIN documents d ON c.document_id = d.id
             WHERE d.kb = ?1 AND c.embedding IS NOT NULL)",
        params![knowledge_base],
        |row| row.get(0),
    )
}

/// Visits every chunk of one knowledge base that has a vector, row by row.
///
/// The rows are read through one streaming statement rather than collected: the
/// caller decodes, scores and keeps at most `k` hits, so neither the corpus's text
/// nor its vectors have to be resident at once. A chunk with a `NULL` vector is not
/// visited at all.
pub fn each_embedded_chunk(
    connection: &Connection,
    knowledge_base: &str,
    mut visit: impl FnMut(StoredChunk),
) -> rusqlite::Result<()> {
    let mut statement = connection.prepare(
        "SELECT d.path, c.ordinal, c.text, c.embedding
           FROM chunks c
           JOIN documents d ON c.document_id = d.id
          WHERE d.kb = ?1 AND c.embedding IS NOT NULL",
    )?;

    let mut rows = statement.query(params![knowledge_base])?;

    while let Some(row) = rows.next()? {
        visit(StoredChunk {
            document: row.get(0)?,
            ordinal: row.get(1)?,
            text: row.get(2)?,
            embedding: row.get(3)?,
        });
    }

    Ok(())
}

/// Visits every chunk of one knowledge base, vector or not, row by row.
///
/// This is the keyword path's read: it needs the text of every chunk, including
/// the ones a failed or skipped embedding left with a `NULL` vector, so the
/// statement has no embedding predicate. The rows stream in citation order —
/// document path, then ordinal — but the caller does not rely on that, because the
/// ranking is the shared comparator's.
pub fn each_chunk(
    connection: &Connection,
    knowledge_base: &str,
    mut visit: impl FnMut(TextChunk),
) -> rusqlite::Result<()> {
    let mut statement = connection.prepare(
        "SELECT d.path, c.ordinal, c.text
           FROM chunks c
           JOIN documents d ON c.document_id = d.id
          WHERE d.kb = ?1
          ORDER BY d.path, c.ordinal",
    )?;

    let mut rows = statement.query(params![knowledge_base])?;

    while let Some(row) = rows.next()? {
        visit(TextChunk {
            document: row.get(0)?,
            ordinal: row.get(1)?,
            text: row.get(2)?,
        });
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    /// The v0.4-01 tables, before any embedding column existed.
    const V0_4_01_SCHEMA: &str = "
    CREATE TABLE knowledge_bases (
        name TEXT PRIMARY KEY,
        root TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        kb TEXT NOT NULL REFERENCES knowledge_bases(name) ON DELETE CASCADE,
        path TEXT NOT NULL,
        UNIQUE(kb, path)
    );
    CREATE TABLE chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        text TEXT NOT NULL,
        UNIQUE(document_id, ordinal)
    );
    ";

    #[test]
    fn a_pre_embedding_file_gains_the_columns_and_keeps_its_rows() {
        let connection = Connection::open_in_memory().expect("in-memory database");
        connection
            .execute_batch(V0_4_01_SCHEMA)
            .expect("the old schema is created");
        connection
            .execute_batch(
                "INSERT INTO knowledge_bases (name, root, created_at)
                 VALUES ('demo', 'docs', '2026-12-01T00:00:00Z');
                 INSERT INTO documents (kb, path) VALUES ('demo', 'notes.md');
                 INSERT INTO chunks (document_id, ordinal, text)
                 VALUES (1, 1, 'kept');",
            )
            .expect("the old rows are written");

        init(&connection).expect("init is idempotent over the old tables");
        migrate(&connection).expect("the first migration");

        assert!(has_column(&connection, "chunks", "embedding").expect("table_info"));
        assert!(has_column(&connection, "knowledge_bases", "embedding_model").expect("table_info"));
        assert!(has_column(&connection, "knowledge_bases", "dimensions").expect("table_info"));

        let text: String = connection
            .query_row("SELECT text FROM chunks WHERE ordinal = 1", [], |row| {
                row.get(0)
            })
            .expect("the old chunk survives");
        let embedding: Option<Vec<u8>> = connection
            .query_row(
                "SELECT embedding FROM chunks WHERE ordinal = 1",
                [],
                |row| row.get(0),
            )
            .expect("the added column reads");

        assert_eq!(text, "kept");
        assert_eq!(embedding, None);
    }

    #[test]
    fn migrating_twice_is_the_same_as_migrating_once() {
        let connection = Connection::open_in_memory().expect("in-memory database");
        connection
            .execute_batch(V0_4_01_SCHEMA)
            .expect("the old schema is created");

        migrate(&connection).expect("the first migration");
        migrate(&connection).expect("the second migration is a no-op");
        migrate(&connection).expect("the third migration is a no-op");

        assert!(has_column(&connection, "chunks", "embedding").expect("table_info"));
        assert!(has_column(&connection, "knowledge_bases", "embedding_model").expect("table_info"));
        assert!(has_column(&connection, "knowledge_bases", "dimensions").expect("table_info"));
    }

    #[test]
    fn a_vector_round_trips_through_its_blob() {
        let vector = vec![0.5_f32, -1.25, 0.0, 3.5];

        assert_eq!(decode_vector(&encode_vector(&vector)), vector);
        assert_eq!(encode_vector(&vector).len(), 16);
    }

    #[test]
    fn a_blob_with_a_partial_tail_decodes_only_whole_values() {
        let bytes = [0_u8, 0, 128, 63, 7_u8];

        assert_eq!(decode_vector(&bytes), vec![1.0_f32]);
    }
}

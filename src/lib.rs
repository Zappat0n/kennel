//! Library surface shared by the `kennel` binary and its integration tests.

pub mod agent;
pub mod callbacks;
pub mod config;
pub mod context;
pub mod llm;
pub mod mcp;
/// Context strategies: which part of the log one request carries, and the
/// summary a strategy may need.
pub mod memory;
/// Retrieval: ingest, chunk, embed, store and search the corpus.
///
/// Ingest extracts each document whole and, for a PDF, swaps the process-wide
/// panic hook around `catch_unwind`, so callers must not ingest from two threads
/// at once (see [`rag::extract::extract`]).
pub mod rag;
pub mod registry;
pub mod replay;
pub mod request;
pub mod state;
/// The one "collapse to a line and cap it" rule, shared by provider errors,
/// embedding errors and search snippets.
pub(crate) mod text;
pub mod tool;
pub mod tools;
pub mod trace;

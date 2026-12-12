//! Extension → text.
//!
//! Text, markdown, CSV and JSON are read as UTF-8; PDF goes through
//! [`pdf_extract`] (ADR 0005). A PDF with no text layer is a named error, never
//! zero silent chunks: a scanned document is a document the operator has to
//! know about. Every failure names the path it belongs to.

use std::fs;
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;

use super::RagError;

/// Extensions read as UTF-8 text. The check is on the lowercased extension, so
/// `NOTES.MD` is markdown too.
const TEXT_EXTENSIONS: &[&str] = &["txt", "md", "markdown", "csv", "json"];

const PDF_EXTENSION: &str = "pdf";

/// Whether a directory walk should ingest this file. An unsupported file is
/// skipped inside a corpus (a `.png` beside the notes is not an error) and is a
/// named error when it is the one file the operator asked to add.
pub fn is_supported(path: &Path) -> bool {
    match extension(path) {
        Some(extension) => {
            extension == PDF_EXTENSION || TEXT_EXTENSIONS.contains(&extension.as_str())
        }
        None => false,
    }
}

/// Reads one document's text, or says why it cannot.
///
/// PDF extraction swaps the process-wide panic hook around `catch_unwind`, so
/// callers must not extract from two threads at once.
pub fn extract(path: &Path) -> Result<String, RagError> {
    match extension(path).as_deref() {
        Some(PDF_EXTENSION) => extract_pdf(path),
        Some(extension) if TEXT_EXTENSIONS.contains(&extension) => extract_text(path),
        _ => Err(RagError::Unsupported {
            path: path.to_owned(),
        }),
    }
}

fn extension(path: &Path) -> Option<String> {
    path.extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
}

fn extract_text(path: &Path) -> Result<String, RagError> {
    let bytes = fs::read(path).map_err(|source| RagError::Read {
        path: path.to_owned(),
        source,
    })?;

    String::from_utf8(bytes).map_err(|source| RagError::Encoding {
        path: path.to_owned(),
        source,
    })
}

/// PDF text extraction, with the extractor's panic treated as its own failure.
///
/// `pdf-extract` is pure Rust and needs no native library, but it parses
/// arbitrary bytes, and a hostile or broken file must be a typed error rather
/// than a dropped process. The default hook is silenced for the duration so the
/// CLI still prints exactly one `error:` line; the hook is process-global, which
/// is why single-threaded use is part of [`extract`]'s contract.
fn extract_pdf(path: &Path) -> Result<String, RagError> {
    let bytes = fs::read(path).map_err(|source| RagError::Read {
        path: path.to_owned(),
        source,
    })?;

    let hook = panic::take_hook();
    panic::set_hook(Box::new(|_| {}));
    let extracted = panic::catch_unwind(AssertUnwindSafe(|| {
        pdf_extract::extract_text_from_mem(&bytes)
    }));
    panic::set_hook(hook);

    let text = match extracted {
        Ok(Ok(text)) => text,
        Ok(Err(error)) => {
            return Err(RagError::Pdf {
                path: path.to_owned(),
                message: error.to_string(),
            });
        }
        Err(_) => {
            return Err(RagError::Pdf {
                path: path.to_owned(),
                message: "the extractor panicked on this file".to_owned(),
            });
        }
    };

    // pdf-extract returns empty text for a page that only draws an image. The
    // operator asked for this document's text, so an empty extraction is a
    // failure that says so, not a document with no chunks.
    if text.trim().is_empty() {
        return Err(RagError::NoTextLayer {
            path: path.to_owned(),
        });
    }

    Ok(text)
}

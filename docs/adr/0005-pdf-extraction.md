# ADR 0005 — PDF extraction with `pdf-extract`

- **Status:** Accepted
- **Date:** 2026-12-11
- **Applies:** v0.4 (T-v04-01), and every later ingest that reads a PDF.

## Context

FR-701 requires a knowledge base to accept PDF, text, markdown, CSV and JSON, and FR-702 requires the ingest pipeline to extract text before chunking. The CLI is one binary that must run on a 2 GB VPS with no service, no container and no package manager step: whatever reads a PDF has to be in the binary and has to be Rust.

The alternative families all fail one of those constraints. Native bindings (`pdfium-render`, `mupdf`) need a platform library shipped beside the executable; a subprocess (`pdftotext`, poppler, `mutool`) makes an external program a runtime dependency and turns its trust boundary into ours. A hand-written decoder over `lopdf` means owning CFF parsing, font encodings and content-stream interpretation — a project of its own, not a step of an ingest task.

The PRD (§11, spike-owned facts) leaves the extractor choice to this task and asks for it to be a measurement, not an assumption.

## Decision

Use the **`pdf-extract` crate, version 0.12**, as the only PDF path, in `src/rag/extract.rs`:

- `pdf_extract::extract_text_from_mem(&bytes)` after the file is read, so a read failure and an extraction failure are separately named errors that both carry the path;
- the crate is pure Rust and pulls no native library and no process;
- the call is wrapped in `std::panic::catch_unwind` and a panic becomes the typed `cannot extract <path>: the extractor panicked on this file` error, so a malformed file is an error line and not a dead process;
- an **empty or whitespace-only extraction is a named error** — `no text layer in <path>`, exit 1. A scanned PDF is a document the operator has to know about; returning zero chunks would look like a successful ingest of an empty file.

Text, markdown, CSV and JSON take no extractor: they are read as bytes and decoded as UTF-8, and invalid UTF-8 is a named error carrying the path.

The ingest reads each supported file whole and holds every extracted text for the whole run in memory, because extraction is all-or-nothing: a failed extraction writes nothing. Peak memory is therefore O(corpus), and there is no per-file byte cap at v0.4.

## Measured facts

Measured on 2026-12-11 on the development machine, against the committed fixtures in `tests/fixtures/pdf/`:

| Fixture | Bytes | `pdf-extract` result |
|---|---|---|
| `text.pdf` | 635 | `"\n\nThe Moon's perigee is 356,500 km."` — one page, one `BT … Tj … ET` text block in Helvetica |
| `scanned.pdf` | 652 | empty text — one page whose only content is a 1×1 image XObject and no text operator |

- The `text.pdf` text layer is a standard Type1 `/Helvetica` font. With `/Encoding /WinAnsiEncoding` declared on the font dictionary the extractor returns the ASCII apostrophe (U+0027); without it the same bytes come back as U+2019. The fixture declares WinAnsi so the extracted sentence is byte-identical to the one the corpus and the tests quote.
- The file is a hand-built PDF with a correct `xref` table and `startxref` offset; `pdftotext` (at `/opt/homebrew/bin/pdftotext`) prints the same sentence for `text.pdf` with the apostrophe as U+2019, and an empty page for `scanned.pdf`. That check was made at authoring time only — neither the tests nor the binary invoke it.
- `cargo test` passes with no network, no API key and no external program: `tests/corpus.rs` ingests `text.pdf` and asserts the extracted chunk contains the sentence, and ingests `scanned.pdf` and asserts exit 1 with `error: no text layer in …`.
- `pdf-extract` 0.12 adds about 65 crates to the build graph's unique names (`cargo tree --prefix none -p pdf-extract`, deduplicated: `lopdf`, font and CFF parsers, `encoding_rs`, `aes`, `flate2` and their dependencies). It adds no runtime service and no shared library.

## Consequences

Positive:

- One binary, no native PDF dependency, no packaged poppler, nothing to install on the VPS beyond the binary itself.
- A scanned or broken PDF is a visible, named failure rather than an empty document in the index.
- Extraction is testable offline with two small committed fixtures, so the PDF path stays covered in CI on every PR.

Negative:

- `pdf-extract` is a best-effort text extractor: it handles ordinary text layers and fonts, not layout reconstruction, tables, forms, annotations, OCR or encrypted files. Anything it cannot decode is an error, and a caller that needs more has to change this decision rather than tune it.
- An empty extraction cannot be distinguished from an image-only page without OCR, which is not in scope. The error text says "no text layer", which is the honest description of both cases.
- The panic guard is process-wide only for the duration of the call: `catch_unwind` does not make the extractor memory-safe against deliberately hostile input beyond the allocator's own guarantees, and a panic hook is swapped briefly so the CLI still prints one `error:` line.

## Rejected alternatives

- **`pdfium-render` + native pdfium.** Rejected: it needs a platform shared library shipped and loaded beside the binary, which breaks "one binary" and adds a per-platform packaging problem for a capability that is a single ingest format at v0.4.
- **`pdftotext` / poppler as a subprocess.** Rejected: it makes an external program a runtime dependency, so a machine without poppler silently loses PDF support or fails at ingest time; it also adds a process to supervise and a second trust boundary, and no test could run offline without the binary installed.
- **Hand-rolled decoding over `lopdf`.** Rejected: correct text extraction means font encodings, CMaps, CFF parsing and content-stream interpretation. That is a subsystem the task does not own, and owning it badly produces garbled chunks that look like a working ingest.
- **OCR fallback for scanned pages.** Rejected for v0.4: it needs a model or a native engine, neither of which fits the binary or the VPS budget. A scanned PDF is reported, not guessed.

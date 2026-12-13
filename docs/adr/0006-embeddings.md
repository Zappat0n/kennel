# ADR 0006 — Embeddings and vector search

- **Status:** Accepted
- **Date:** 2026-12-12
- **Applies:** v0.4 (T-v04-02), and every later ingest or search that embeds text — memory (T-v05-05/T-v05-06) reuses the client and the encoding.

## Context

FR-702 requires ingest to embed the chunks it stores, and FR-703 requires cosine similarity over those embeddings with top-k and a score threshold. The CLI has exactly one provider: the OpenAI-compatible endpoint that `kennel ask` already talks to, configured by `KENNEL_BASE_URL`, `KENNEL_API_KEY` and `KENNEL_MODEL`. PRD §11 decision 1 settles the shape — a knowledge base inherits the default provider and stores `embedding_model` and `dimensions`; there is no separate embedding-only provider type — and leaves the endpoint's response shape, batch limits and dimensions to this task as measured facts.

Two things have to be decided here that the PRD does not: how a vector becomes a column, and what happens to a state file written before embeddings existed. The second matters because v0.4-01 shipped a schema without them and a refusal to open an old file would be a data loss the owner rejected.

## Decision

**One client, one endpoint.** `src/rag/embed.rs` posts `{"model": …, "input": [ … ]}` to `{base_url}/embeddings` and reads `{"data": [{"index": …, "embedding": [ … ]}]}`. It shares the chat client's transport — the same base URL, `Authorization: Bearer <key>`, rustls, a 60 s timeout and a `kennel/<version>` user agent — so the provider configuration stays one thing. Entries are sorted by `index` and checked to cover `0..n` with one non-empty vector each, all of the same length; anything else — a missing or repeated index, an empty vector, a ragged answer whose later vector differs from the first — is a shape error rather than a silently rotated or half-scored result.

**The vector is a little-endian `f32` blob.** `chunks.embedding` is `BLOB` and holds `value.to_le_bytes()` for each component in order; `knowledge_bases.dimensions` is that blob's length in floats, and is what lets a stored vector be compared with a query vector's length. A blob whose length is not a multiple of four decodes to the whole values it holds and its shorter vector is then skipped by the length check, never read out of bounds.

**One model per knowledge base.** `knowledge_bases.embedding_model` is written on every ingest and the stored value wins over the caller's: adding to an existing corpus whose model differs is refused with both names and the way out (`corpus remove <name>` then add again), before any embedding call — two models' vectors are not in the same space, so mixing them would produce scores that look like retrieval and are not. The same refusal covers a produced vector length that differs from the stored `dimensions`, because that is the same problem wearing a different hat. A row from v0.4-01 has `NULL` for both, so it adopts the caller's model instead of facing a mismatch. The pin is re-read inside the ingest's write transaction, and that read is the authoritative one, so two overlapping `corpus add` runs cannot pin the same base to two models or two lengths: the commit that loses the race is refused by SQLite rather than mixing vectors.

**64 inputs per request.** The client sends `texts.chunks(64)`, so a 41-chunk corpus is one request and 65 chunks are two. This is our cap, not the provider's limit: the gateway accepted 2048 inputs in one request when measured (below). It is a documented constant rather than a flag because nothing at v0.4 has a reason to change it.

**Cosine in Rust, with a deterministic tie-break.** `kennel search` embeds the query once with the corpus's stored model, decodes every chunk's vector, scores it, drops `score < min_score` and sorts by score descending, then document path ascending, then ordinal ascending, and truncates to `k`. Ties are therefore reproducible: two runs over an unchanged corpus print the same lines in the same order. A zero vector has no direction and scores `0.0` instead of a NaN that would poison the sort; a vector of another length is skipped, not an error, because one stale row must not fail a query.

**`NULL` is not a score.** A chunk with no vector is not searchable by the cosine path: it is skipped, not scored as zero, because zero would rank it below a genuinely unrelated chunk and pretend it had been measured. A knowledge base with a `NULL` model — one ingested before this task — has nothing to embed the query with, so it answers no hits in the default search mode, before the config is resolved: without a config, a key or a network call. The keyword path (T-v04-03) reads the text of every chunk whether or not it carries a vector, so `--mode keyword` queries such a corpus offline. There is no lazy backfill during search: re-running `corpus add` over the same root embeds every chunk and replaces the old rows, which is the one path that fills them.

**The state file migrates in place.** `store::migrate` reads `PRAGMA table_info` for each table and issues `ALTER TABLE … ADD COLUMN` for the columns that are missing (`chunks.embedding`, `knowledge_bases.embedding_model`, `knowledge_bases.dimensions`), all nullable. It runs on every open, after `init`, so it is idempotent; it never rebuilds, copies or refuses, so a v0.4-01 file keeps every row it had, with `NULL` vectors.

**`corpus add` now needs the provider.** Ingest makes one or more `/embeddings` requests before its single write transaction, so a missing key or base URL is a config error (exit 2) and a provider failure is one `error:` line and exit 1 with the corpus unchanged. A chat model is not part of that resolution: `corpus add` and `search` read the base URL, the key and the embedding model only, so a machine with no `KENNEL_MODEL` can still ingest and query — a chat model stays required for `ask` and `provider check`. Extraction, chunking and every embedding call happen before the transaction, because a write transaction must not span a network call (architecture §8). `corpus list` and `corpus remove` stay offline.

**Search output is a citation, not a document.** One line per hit: `{:.2}` score, two spaces, `document#ordinal` padded to the widest citation in characters, two spaces, then a snippet of at most 160 characters with every run of whitespace collapsed to one space and an `…` in the last position when the text was cut. No hits prints nothing and exits 0.

## Measured facts

Measured on 2026-12-12 on the development machine, against the configured gateway (`https://opencode.ai/inference/go/openai/v1`) with the real key and `text-embedding-3-small`:

| Fact | Measurement |
|---|---|
| Endpoint shape | `POST /embeddings` with `{"model": …, "input": [ … ]}` returns `{"data": [{"index": 0, "embedding": [ … ]}], "usage": { … }}`; `usage` also carries an `opencode` billing block that the client ignores |
| Dimensions | 1536 floats per vector; a stored blob is 6144 bytes |
| Batch limit | 64, 65, 300 and 2048 inputs were each accepted in one request with one vector per input, so 64 is the client's cap, not the provider's ceiling |
| Ingest | `kennel corpus add tests/fixtures/corpus --name demo` embedded all 41 chunks; `knowledge_bases` recorded `text-embedding-3-small` / `1536`, and all 41 `chunks` rows held a 6144-byte blob |
| Auth | the endpoint accepted a request with only `Authorization`, `Content-Type` and `User-Agent`; unlike `/chat/completions` it needs no `x-opencode-session`, so the embedder does not send one |
| Search | the ranked output recorded in `docs/tasks.md` T-v04-02 is a live run of the shipped binary against this corpus; its top hit was `moon.md#2` at 0.58 and an unrelated query returned nothing |

The `corpus add` and `search` paths were also exercised against a local stub `/embeddings` endpoint in `tests/corpus.rs` and `tests/search.rs`, which is what runs in CI. The numbers above are the live run, not the stub's.

A provider error body is read through the same 1 MiB cap as the fetch tool — a body over it keeps only the cap — and is echoed only after `crate::text::scrub_secrets` has replaced a `Bearer <token>` run and any key-shaped identifier with `[redacted]`, because the body is the gateway's own text and may reflect the request it was sent; the result is then collapsed and capped like every other error line.

## Consequences

Positive:

- Ingest and search need no new configuration: the provider that answers chat also answers embeddings, and one model name is one field.
- Comparing a query with a corpus is a pure Rust loop over already-stored bytes, so `cargo test` covers ranking without a provider, a key or a network.
- Scoring streams the corpus and holds only the top `k`, so a query's memory is bounded by `k` however large the corpus is, and a corpus with no embedded chunk answers without a provider call at all.
- An old state file opens and works; the migration is additive, so a downgrade to v0.4-01 still reads the tables it knows.

Negative:

- `corpus add` is no longer a local command. It costs one embedding call per 64 chunks, and re-adding a document re-embeds it even when its text did not change — there is no content hash to skip with.
- A corpus ingested with one model cannot be topped up with another. Changing models means removing the knowledge base and adding it again, which loses its `created_at` and any document the root no longer contains.
- Vectors live in the same row as the text, so a 1536-dimension corpus is roughly 6 KB of blob per 800 characters of text. That is the storage cost of not having a separate vector store, and it is the reason the corpus size cap is a later task.
- Cosine over every chunk is still linear in the corpus even though it streams: fine at v0.4's fixture scale, and the reason the keyword fallback (T-v04-03) and the platform store's FTS5 index exist.

## Rejected alternatives

- **A separate embeddings provider and a second key.** Rejected by PRD §11 decision 1: it doubles the configuration surface for a capability that always points at the same gateway, and it is not what the owner decided.
- **Storing normalized vectors and writing the norm as a column.** Rejected: it is one more column to keep honest, and the norm is cheap to recompute over 1536 floats at query time.
- **Ranking in SQL with an extension or a virtual table.** Rejected: SQLite has no cosine, and a loadable extension breaks the "one binary, no service" constraint. Loading every vector of the corpus into Rust is what the task is anyway.
- **Refusing to open a v0.4-01 state file.** Rejected by the owner: an old file must migrate in place, keep its rows, and pay nothing until the corpus is added again.
- **Backfilling missing vectors during search.** Rejected: a query would silently become a write and a set of provider calls, and a read-only command would change the corpus. Re-running `corpus add` is explicit and is the one path that embeds.

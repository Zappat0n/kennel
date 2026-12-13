//! Retrieval, second half: one query, cosine and a ranked list.
//!
//! Every vector is already in the state file, so a search is one embedding call
//! for the query and then pure Rust: each stored vector is decoded as its row is
//! read, scored against the query with cosine, dropped if it is below the
//! threshold, and kept only if it is better than the worst of the top `k`. Nothing
//! is ranked in SQL, because the score is not a column and SQLite has no cosine.
//!
//! Two rules keep the ordering stable and honest (ADR 0006):
//!
//! - a chunk with a `NULL` vector — ingested before v0.4-02 — is skipped, not
//!   scored as zero, because zero would rank it below a genuinely unrelated
//!   chunk and pretend it had been measured;
//! - equal scores are ordered by document path and then ordinal, so a repeated
//!   query over an unchanged corpus always prints the same lines.
//!
//! A cut snippet is 160 characters, the last of them `…`; whitespace collapses to
//! single spaces so a citation stays one terminal line.
//!
//! The keyword path ([`super::keyword`]) reuses this module's [`Hit`], its
//! threshold, its `k` and its [`order`], so the two modes cannot drift into two
//! query contracts; only the score and the snippet's anchor differ.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rusqlite::Connection;

use super::RagError;
use super::embed::Embedder;
use super::store;

/// How many hits `kennel search` returns unless `--k` says otherwise.
pub const DEFAULT_K: usize = 5;

/// The score a chunk must reach to be a hit unless `--min-score` says otherwise.
/// Cosine on unrelated text sits well below this; on a corpus of real documents
/// it is the difference between "related" and "shares a stop word".
pub const DEFAULT_MIN_SCORE: f32 = 0.35;

/// The longest snippet a hit carries, ellipsis included.
pub const SNIPPET_CHARS: usize = 160;

/// One search result: how well the chunk matched, and enough to cite it.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub score: f32,
    pub document: String,
    pub ordinal: i64,
    pub snippet: String,
}

/// Whether a knowledge base can answer a query at all, and with which model.
///
/// This is the one place the policy lives, so the CLI's prologue and
/// [`search`]'s own guard cannot drift apart: both call [`readiness`] rather
/// than each re-deriving the same three-way answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Readiness {
    /// No knowledge base with that name.
    Missing,
    /// Nothing to rank: no pinned model, or no chunk carrying a vector.
    Idle,
    /// A query can be ranked; embed it with this model.
    Ready(String),
}

/// Decides what a query against `knowledge_base` can do, before spending a call.
///
/// `None` from [`store::embedding_target`] is [`Readiness::Missing`]: there is no
/// row, so there is nothing to rank and no model to rank it with. A row whose
/// `embedding_model` is `NULL` was written before v0.4-02, and a row with a model
/// but no chunk whose `embedding` is set has nothing to score — both are
/// [`Readiness::Idle`], and re-running `corpus add` is what fills either. Anything
/// left is [`Readiness::Ready`] with the model the corpus was pinned to.
///
/// Neither read leaves the state file — a row lookup and an `EXISTS` — so every
/// answer here costs no network call; only [`Readiness::Ready`] leads to one.
pub fn readiness(connection: &Connection, knowledge_base: &str) -> Result<Readiness, RagError> {
    let Some(target) = store::embedding_target(connection, knowledge_base)? else {
        return Ok(Readiness::Missing);
    };

    let Some(model) = target.model else {
        return Ok(Readiness::Idle);
    };

    if !store::has_embedded_chunks(connection, knowledge_base)? {
        return Ok(Readiness::Idle);
    }

    Ok(Readiness::Ready(model))
}

/// Embeds one query and ranks the knowledge base's chunks against it.
///
/// Whether there is anything to rank, and with which model, is [`readiness`]'s
/// decision — and this re-asks it, so a library caller that never saw the CLI's
/// prologue cannot turn a missing knowledge base into an empty answer. A base that
/// is missing is [`RagError::MissingKnowledgeBase`], the same answer `corpus
/// remove` gives; an idle one has no hits and makes no network call.
pub fn search(
    connection: &Connection,
    embedder: &Embedder,
    knowledge_base: &str,
    query: &str,
    k: usize,
    min_score: f32,
) -> Result<Vec<Hit>, RagError> {
    let model = match readiness(connection, knowledge_base)? {
        Readiness::Missing => {
            return Err(RagError::MissingKnowledgeBase {
                name: knowledge_base.to_owned(),
            });
        }
        Readiness::Idle => return Ok(Vec::new()),
        Readiness::Ready(model) => model,
    };

    // Nowhere to put a hit when `k` is zero, so the query is not embedded.
    if k == 0 {
        return Ok(Vec::new());
    }

    // The corpus was embedded with this model, so the query must be too: a
    // vector from another model is not in the same space.
    let embedder = embedder.with_model(&model);
    let vectors = embedder.embed(&[query])?;
    let Some(query_vector) = vectors.first() else {
        return Ok(Vec::new());
    };

    let mut top = TopHits::new(k);

    // One row at a time: the corpus is never collected, and the heap stays at
    // most `k` hits however many chunks the knowledge base holds.
    store::each_embedded_chunk(connection, knowledge_base, |chunk| {
        let stored = store::decode_vector(&chunk.embedding);

        // A vector of another length is a row this model cannot score; skipping
        // it is the same answer as a `NULL` vector.
        let Some(score) = cosine(query_vector, &stored) else {
            return;
        };

        if score < min_score {
            return;
        }

        top.push(Hit {
            score,
            document: chunk.document,
            ordinal: chunk.ordinal,
            snippet: snippet(&chunk.text),
        });
    })?;

    Ok(top.into_sorted())
}

/// The auto rule for a caller that already holds a [`Readiness`] answer: cosine
/// first, keywords only when a vector-ready corpus produced nothing.
///
/// This is `kennel search`'s `--mode auto` policy and the `search_knowledge`
/// tool's, in one place, so the two cannot drift apart:
///
/// - [`Readiness::Missing`] is [`RagError::MissingKnowledgeBase`], the answer
///   `corpus remove` and [`search`] give;
/// - [`Readiness::Idle`] is no hits and no request. The fallback exists for a near
///   miss on a vector-ready corpus, so an unembedded or legacy corpus keeps
///   meaning "nothing to rank" rather than becoming a keyword answer;
/// - [`Readiness::Ready`] runs [`search`] and, only when that produced nothing at
///   or above `min_score`, asks the other question with
///   [`super::keyword::search`] — does the chunk hold the caller's word.
///
/// The decision is a parameter rather than a second [`readiness`] read here
/// because `kennel search` must make it *before* it resolves config and builds the
/// embedder: it asks once and passes the answer, instead of re-deriving the rule.
pub fn search_ready(
    connection: &Connection,
    embedder: &Embedder,
    knowledge_base: &str,
    readiness: &Readiness,
    query: &str,
    k: usize,
    min_score: f32,
) -> Result<Vec<Hit>, RagError> {
    match readiness {
        Readiness::Missing => Err(RagError::MissingKnowledgeBase {
            name: knowledge_base.to_owned(),
        }),
        Readiness::Idle => Ok(Vec::new()),
        Readiness::Ready(_) => {
            let hits = search(connection, embedder, knowledge_base, query, k, min_score)?;

            if hits.is_empty() {
                return super::keyword::search(connection, knowledge_base, query, k, min_score);
            }

            Ok(hits)
        }
    }
}

/// [`search_ready`] with the readiness question still to be asked: one query,
/// cosine first, keywords as the fallback.
///
/// It asks [`readiness`] and hands the answer over, so a caller holding a
/// connection and an embedder — the `search_knowledge` tool — answers with the
/// same hits the CLI prints without re-deriving the three-way decision.
pub fn search_auto(
    connection: &Connection,
    embedder: &Embedder,
    knowledge_base: &str,
    query: &str,
    k: usize,
    min_score: f32,
) -> Result<Vec<Hit>, RagError> {
    let readiness = readiness(connection, knowledge_base)?;

    search_ready(
        connection,
        embedder,
        knowledge_base,
        &readiness,
        query,
        k,
        min_score,
    )
}

/// At most `k` hits, kept while the corpus streams past.
///
/// A `BinaryHeap` is a max-heap whose `Ord` is [`order`], so its top is the *worst*
/// hit still kept — the one a better hit replaces. Draining and sorting it with the
/// same comparator is what makes the printed order identical to the naive
/// "score every chunk, sort, truncate" it replaces.
pub(super) struct TopHits {
    k: usize,
    heap: BinaryHeap<Ranked>,
}

impl TopHits {
    pub(super) fn new(k: usize) -> Self {
        TopHits {
            k,
            heap: BinaryHeap::new(),
        }
    }

    pub(super) fn push(&mut self, hit: Hit) {
        if self.k == 0 {
            return;
        }

        let ranked = Ranked(hit);

        if self.heap.len() < self.k {
            self.heap.push(ranked);
        } else if let Some(worst) = self.heap.peek()
            && order(&ranked.0, &worst.0) == Ordering::Less
        {
            self.heap.pop();
            self.heap.push(ranked);
        }
    }

    pub(super) fn into_sorted(self) -> Vec<Hit> {
        let mut hits: Vec<Hit> = self.heap.into_iter().map(|ranked| ranked.0).collect();
        hits.sort_by(order);

        hits
    }
}
/// A [`Hit`] with the total order [`order`] gives it, so it can live in a heap.
///
/// `Hit` holds an `f32` and so cannot be `Ord` itself; the wrapper's whole job is
/// that ordering, and it is the only place the comparator reaches the heap.
#[derive(PartialEq)]
struct Ranked(Hit);

impl Eq for Ranked {}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        order(&self.0, &other.0)
    }
}

/// The rank order: score descending, then document path ascending, then ordinal
/// ascending.
///
/// The last two keys are what make equal scores reproducible: `search` sorts a
/// slice whose order came from SQL, and SQL promises nothing, so without them a
/// repeated query over an unchanged corpus could print the same lines in another
/// order. A NaN score cannot occur (cosine returns a number, at worst `0.0`), so
/// the fallback is only there to keep the comparator total.
pub(super) fn order(left: &Hit, right: &Hit) -> Ordering {
    right
        .score
        .partial_cmp(&left.score)
        .unwrap_or(Ordering::Equal)
        .then_with(|| left.document.cmp(&right.document))
        .then_with(|| left.ordinal.cmp(&right.ordinal))
}

/// Cosine similarity, or `None` when the vectors cannot be compared.
///
/// A length mismatch is `None` rather than an error: one stale row must not fail
/// the whole query. A zero vector has no direction, so its similarity is defined
/// as `0.0` instead of a NaN that would poison the sort.
pub fn cosine(left: &[f32], right: &[f32]) -> Option<f32> {
    if left.len() != right.len() {
        return None;
    }

    let mut dot = 0.0;
    let mut left_norm = 0.0;
    let mut right_norm = 0.0;

    for (left, right) in left.iter().zip(right) {
        dot += left * right;
        left_norm += left * left;
        right_norm += right * right;
    }

    if left_norm == 0.0 || right_norm == 0.0 {
        return Some(0.0);
    }

    Some(dot / (left_norm.sqrt() * right_norm.sqrt()))
}

/// The first [`SNIPPET_CHARS`] characters of `text`, on one line.
///
/// Every run of whitespace — a newline between paragraphs, a tab in a table —
/// becomes one space, so the snippet is a single terminal line; the collapse and
/// the cap, ellipsis included, are [`crate::text::capped_line`]'s.
pub fn snippet(text: &str) -> String {
    crate::text::capped_line(text, SNIPPET_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: Option<f32>, expected: f32) {
        let actual = actual.expect("the vectors are comparable");

        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn identical_vectors_score_one() {
        assert_close(cosine(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 1.0);
    }

    #[test]
    fn orthogonal_vectors_score_zero() {
        assert_close(cosine(&[1.0, 0.0], &[0.0, 1.0]), 0.0);
    }

    #[test]
    fn opposite_vectors_score_minus_one() {
        assert_close(cosine(&[1.0, 0.0], &[-1.0, 0.0]), -1.0);
    }

    #[test]
    fn a_zero_vector_scores_zero_rather_than_nan() {
        assert_close(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }

    #[test]
    fn vectors_of_different_lengths_are_not_comparable() {
        assert_eq!(cosine(&[1.0, 2.0], &[1.0]), None);
    }

    fn hit(score: f32, document: &str, ordinal: i64) -> Hit {
        Hit {
            score,
            document: document.to_owned(),
            ordinal,
            snippet: String::new(),
        }
    }

    /// Equal scores fall to document path and then ordinal, whatever order the
    /// slice arrived in. Removing either key leaves this order wrong.
    #[test]
    fn equal_scores_rank_by_document_path_then_ordinal() {
        let mut hits = [
            hit(1.0, "zeta.md", 2),
            hit(0.5, "alpha.md", 2),
            hit(1.0, "zeta.md", 1),
            hit(1.0, "alpha.md", 1),
        ];

        hits.sort_by(order);

        let ranked: Vec<(&str, i64)> = hits
            .iter()
            .map(|hit| (hit.document.as_str(), hit.ordinal))
            .collect();

        assert_eq!(
            ranked,
            vec![
                ("alpha.md", 1),
                ("zeta.md", 1),
                ("zeta.md", 2),
                ("alpha.md", 2),
            ]
        );
    }

    /// The bounded selection must print exactly what "score all, sort, truncate"
    /// prints, ties included: the heap is the only place outside [`order`] that
    /// decides which hits survive.
    #[test]
    fn the_bounded_selection_matches_the_naive_sort_and_truncate() {
        let corpus = [
            hit(0.9, "alpha.md", 1),
            hit(0.42, "zeta.md", 2),
            hit(0.9, "zeta.md", 1),
            hit(0.42, "alpha.md", 2),
            hit(0.7, "moon.md", 3),
            hit(0.42, "moon.md", 1),
            hit(0.9, "alpha.md", 2),
        ];

        for k in 1..=corpus.len() + 2 {
            let mut naive = corpus.to_vec();
            naive.sort_by(order);
            naive.truncate(k);

            let mut top = TopHits::new(k);

            for hit in &corpus {
                top.push(hit.clone());
            }

            assert_eq!(top.into_sorted(), naive, "k={k}");
        }
    }

    #[test]
    fn a_zero_k_keeps_nothing() {
        let mut top = TopHits::new(0);
        top.push(hit(1.0, "alpha.md", 1));

        assert!(top.into_sorted().is_empty());
    }

    #[test]
    fn a_short_snippet_is_returned_whole_with_whitespace_collapsed() {
        assert_eq!(
            snippet("The Moon\norbits\tEarth."),
            "The Moon orbits Earth."
        );
    }

    #[test]
    fn a_long_snippet_is_cut_to_the_cap_and_ends_with_an_ellipsis() {
        let text = "a".repeat(SNIPPET_CHARS + 10);
        let cut = snippet(&text);

        assert_eq!(cut.chars().count(), SNIPPET_CHARS);
        assert!(cut.ends_with('…'), "snippet: {cut:?}");
    }

    /// The cut is on a character boundary, so a multi-byte character is never
    /// split in half.
    #[test]
    fn a_multibyte_snippet_is_cut_on_a_boundary() {
        let text: String = std::iter::repeat_n("🦀", SNIPPET_CHARS + 1).collect();
        let cut = snippet(&text);

        assert_eq!(cut.chars().count(), SNIPPET_CHARS);
        assert_eq!(
            cut.chars().filter(|character| *character == '🦀').count(),
            SNIPPET_CHARS - 1
        );
    }

    /// A state file holding one knowledge base `demo`, pinned to `model` when
    /// there is one, with each of `embeddings` stored as a chunk of `moon.md`.
    ///
    /// `None` for the model is a corpus from before v0.4-02, which
    /// [`store::upsert_knowledge_base`] cannot write — it always takes a model —
    /// so the column is cleared the way that migration would have left it.
    fn demo(model: Option<&str>, embeddings: &[Option<Vec<f32>>]) -> Connection {
        let connection = Connection::open_in_memory().expect("in-memory database");
        store::init(&connection).expect("the corpus tables");
        store::migrate(&connection).expect("the embedding columns");

        store::upsert_knowledge_base(
            &connection,
            "demo",
            "docs",
            "2026-12-01T00:00:00Z",
            model.unwrap_or_default(),
            None,
        )
        .expect("the knowledge base");

        if model.is_none() {
            connection
                .execute("UPDATE knowledge_bases SET embedding_model = NULL", [])
                .expect("a corpus from before embeddings");
        }

        let document =
            store::upsert_document(&connection, "demo", "moon.md").expect("the document");

        for (index, embedding) in embeddings.iter().enumerate() {
            store::insert_chunk(
                &connection,
                document,
                index as i64 + 1,
                "the Moon orbits Earth",
                embedding.as_deref(),
            )
            .expect("the chunk");
        }

        connection
    }

    /// A name the state file does not hold is the one answer that cannot be
    /// empty: `search` must still error on it, `k == 0` or not.
    #[test]
    fn an_unknown_name_is_missing() {
        let connection = demo(Some("text-embedding-3-small"), &[]);

        assert_eq!(
            readiness(&connection, "absent").expect("the state file reads"),
            Readiness::Missing
        );
    }

    /// A corpus from before v0.4-02 has vectors but no model, so there is no model
    /// to embed a query with. Both vectors are present and irrelevant: without a
    /// model the corpus is idle.
    #[test]
    fn a_corpus_without_a_model_is_idle() {
        let connection = demo(None, &[Some(vec![1.0, 0.0])]);

        assert_eq!(
            readiness(&connection, "demo").expect("the state file reads"),
            Readiness::Idle
        );
    }

    #[test]
    fn a_model_with_no_chunk_is_idle() {
        let connection = demo(Some("text-embedding-3-small"), &[]);

        assert_eq!(
            readiness(&connection, "demo").expect("the state file reads"),
            Readiness::Idle
        );
    }

    /// A chunk whose embedding call did not include it stays in the corpus with a
    /// `NULL` vector and is not searchable, so a model with only those is idle.
    #[test]
    fn a_model_with_only_null_vectors_is_idle() {
        let connection = demo(Some("text-embedding-3-small"), &[None]);

        assert_eq!(
            readiness(&connection, "demo").expect("the state file reads"),
            Readiness::Idle
        );
    }

    /// One embedded chunk is enough to rank, and the model the answer carries is
    /// the one the corpus was pinned to — not the one the caller arrived with.
    #[test]
    fn a_model_with_an_embedded_chunk_is_ready() {
        let connection = demo(
            Some("text-embedding-3-small"),
            &[None, Some(vec![1.0, 0.0])],
        );

        assert_eq!(
            readiness(&connection, "demo").expect("the state file reads"),
            Readiness::Ready("text-embedding-3-small".to_owned())
        );
    }
}

//! Retrieval, second half: one query, cosine and a ranked list.
//!
//! Every vector is already in the state file, so a search is one embedding call
//! for the query and then pure Rust: decode each stored vector, score it against
//! the query with cosine, drop what is below the threshold and sort. Nothing is
//! ranked in SQL, because the score is not a column and SQLite has no cosine.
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

use std::cmp::Ordering;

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

/// Embeds one query and ranks the knowledge base's chunks against it.
///
/// A knowledge base that does not exist is [`RagError::MissingKnowledgeBase`],
/// the same answer `corpus remove` gives. One that predates embeddings has no
/// model to embed with and no vector to compare, so it has no hits and makes no
/// network call: re-running `corpus add` is what fills it.
pub fn search(
    connection: &Connection,
    embedder: &Embedder,
    knowledge_base: &str,
    query: &str,
    k: usize,
    min_score: f32,
) -> Result<Vec<Hit>, RagError> {
    let Some(target) = store::embedding_target(connection, knowledge_base)? else {
        return Err(RagError::MissingKnowledgeBase {
            name: knowledge_base.to_owned(),
        });
    };

    let Some(model) = target.model else {
        return Ok(Vec::new());
    };

    // The corpus was embedded with this model, so the query must be too: a
    // vector from another model is not in the same space.
    let embedder = embedder.with_model(&model);
    let vectors = embedder.embed(&[query])?;
    let Some(query_vector) = vectors.first() else {
        return Ok(Vec::new());
    };

    let mut hits = Vec::new();

    for chunk in store::chunks_with_embeddings(connection, knowledge_base)? {
        let stored = store::decode_vector(&chunk.embedding);

        // A vector of another length is a row this model cannot score; skipping
        // it is the same answer as a `NULL` vector.
        let Some(score) = cosine(query_vector, &stored) else {
            continue;
        };

        if score < min_score {
            continue;
        }

        hits.push(Hit {
            score,
            document: chunk.document,
            ordinal: chunk.ordinal,
            snippet: snippet(&chunk.text),
        });
    }

    hits.sort_by(order);

    hits.truncate(k);

    Ok(hits)
}

/// The rank order: score descending, then document path ascending, then ordinal
/// ascending.
///
/// The last two keys are what make equal scores reproducible: `search` sorts a
/// slice whose order came from SQL, and SQL promises nothing, so without them a
/// repeated query over an unchanged corpus could print the same lines in another
/// order. A NaN score cannot occur (cosine returns a number, at worst `0.0`), so
/// the fallback is only there to keep the comparator total.
fn order(left: &Hit, right: &Hit) -> Ordering {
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
}

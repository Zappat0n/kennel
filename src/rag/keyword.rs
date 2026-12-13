//! Retrieval's keyword path: a term-coverage ranking over the same chunks.
//!
//! Cosine answers "what is this text about", which is the right question for most
//! queries but a blunt one for a rare exact word: an unseen term can push a whole
//! chunk below the threshold while the word is right there in it. FR-703 therefore
//! asks for a keyword fallback with the same query contract, and this module is it:
//! the same [`Hit`], the same `--k`, the same `--min-score` and the same ordering
//! as [`super::search`].
//!
//! The index is built per query, in memory, from the stored chunk text: an
//! inverted index over the query's distinct terms, so there is no postings table,
//! no schema change and no ingest change. That is the v0.4 engine; the SQLite FTS5
//! form replaces it at v0.8 with the platform store (ADR 0003), keeping the same
//! query contract and the same tests.
//!
//! Keywords need no provider: this path never resolves config, never builds an
//! [`super::Embedder`] and never makes a request, so a corpus can be queried
//! offline — including one ingested before embeddings existed (T-v04-02).

use std::collections::{HashMap, HashSet};

use rusqlite::Connection;

use super::RagError;
use super::search::{Hit, SNIPPET_CHARS, TopHits};
use super::store;

/// How much of the text before the match a fallback snippet may keep, so a match
/// in the middle of a very long sentence still appears in the window.
const LEAD_IN_CHARS: usize = 60;

/// Splits `text` into lowercase alphanumeric runs.
///
/// Everything that is not a letter or a digit separates tokens, so punctuation,
/// whitespace and symbols all end a run; digits are kept because `27.3` is a
/// two-term lookup worth trying and `2009` is a year. Lowercasing is Unicode-aware,
/// so `Café` and `CAFÉ` are the same term. There is no stop-word list: one would be
/// language-specific and would silently drop a term the caller asked for.
pub fn tokenize(text: &str) -> Vec<String> {
    tokens_with_offsets(text)
        .into_iter()
        .map(|(token, _)| token)
        .collect()
}

/// [`tokenize`], with each token's start as a char index.
///
/// The offsets are char indices rather than bytes, so [`match_snippet`] can slice
/// the text with `chars().skip(..)` and never split a multi-byte character.
fn tokens_with_offsets(text: &str) -> Vec<(String, usize)> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut start = 0;

    for (index, character) in text.chars().enumerate() {
        if character.is_alphanumeric() {
            if current.is_empty() {
                start = index;
            }

            current.extend(character.to_lowercase());
        } else if !current.is_empty() {
            tokens.push((std::mem::take(&mut current), start));
        }
    }

    if !current.is_empty() {
        tokens.push((current, start));
    }

    tokens
}

/// Ranks every chunk of `knowledge_base` by how many distinct query terms it holds.
///
/// The score is `terms found / terms asked`, in `0.0..=1.0`, so a chunk holding
/// every term scores `1.0` and one holding half of two scores `0.5`. Repeated query
/// words collapse to one term, and a query that tokenizes to nothing has no hits —
/// not an error, because a punctuation-only query is a query the corpus cannot
/// contain. `k == 0` returns nothing and reads nothing beyond the knowledge base
/// row.
///
/// A name the state file does not hold is [`RagError::MissingKnowledgeBase`], the
/// same answer `corpus remove` and [`super::search`] give. Everything else is a
/// hit: chunks are read whether or not they carry a vector, because keyword
/// matching needs only their text.
pub fn search(
    connection: &Connection,
    knowledge_base: &str,
    query: &str,
    k: usize,
    min_score: f32,
) -> Result<Vec<Hit>, RagError> {
    // The row is the knowledge base's existence, read the way `corpus remove`
    // reads it; nothing here depends on its embedding model.
    if store::embedding_target(connection, knowledge_base)?.is_none() {
        return Err(RagError::MissingKnowledgeBase {
            name: knowledge_base.to_owned(),
        });
    }

    // Nowhere to put a hit when `k` is zero, so the corpus is not indexed.
    if k == 0 {
        return Ok(Vec::new());
    }

    let terms = distinct(tokenize(query));

    if terms.is_empty() {
        return Ok(Vec::new());
    }

    let mut chunks = Vec::new();

    store::each_chunk(connection, knowledge_base, |chunk| chunks.push(chunk))?;

    if chunks.is_empty() {
        return Ok(Vec::new());
    }

    let postings = index(&chunks, &terms);
    let mut found = vec![0_usize; chunks.len()];

    // The postings hold chunk indices rather than text, so one occurrence of a
    // term per chunk is already collapsed by the index. Counting terms here is
    // therefore counting *distinct* terms found.
    for term in &terms {
        if let Some(indices) = postings.get(term) {
            for index in indices {
                found[*index] += 1;
            }
        }
    }

    let asked = terms.len() as f32;
    let mut top = TopHits::new(k);

    for (index, chunk) in chunks.iter().enumerate() {
        if found[index] == 0 {
            continue;
        }

        let score = found[index] as f32 / asked;

        if score < min_score {
            continue;
        }

        top.push(Hit {
            score,
            document: chunk.document.clone(),
            ordinal: chunk.ordinal,
            snippet: match_snippet(&chunk.text, &terms),
        });
    }

    Ok(top.into_sorted())
}

/// The terms to score, in query order, with repeats removed.
///
/// Order is kept because a term vector is what [`match_snippet`] searches with,
/// and it is the query's own order; the map's order never reaches the output,
/// which is [`TopHits`]' comparator.
fn distinct(tokens: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();

    tokens
        .into_iter()
        .filter(|token| seen.insert(token.clone()))
        .collect()
}

/// The inverted index: each wanted term to the chunks that hold it, once each.
///
/// Only the query's terms are indexed — the rest of the corpus's vocabulary has no
/// reader — but it is still an index built from the stored text, which is what the
/// v0.8 FTS5 table will replace.
fn index(chunks: &[store::TextChunk], terms: &[String]) -> HashMap<String, Vec<usize>> {
    let wanted: HashSet<&str> = terms.iter().map(String::as_str).collect();
    let mut postings: HashMap<String, Vec<usize>> = HashMap::new();

    for (index, chunk) in chunks.iter().enumerate() {
        let mut seen = HashSet::new();

        for (token, _) in tokens_with_offsets(&chunk.text) {
            if wanted.contains(token.as_str()) && seen.insert(token.clone()) {
                postings.entry(token).or_default().push(index);
            }
        }
    }

    postings
}

/// The snippet for a keyword hit: the sentence that holds the first matched term,
/// capped and collapsed like every other snippet.
///
/// A sentence can start further back than a 160-character window reaches, so when
/// the match would fall outside it the snippet starts at a word boundary up to
/// [`LEAD_IN_CHARS`] before the match instead: the matched term is always visible,
/// which a chunk-start snippet cannot promise. A text with no wanted term falls
/// back to the chunk-start snippet [`super::search`] uses, so the shape is one
/// rule with two entry points.
pub fn match_snippet(text: &str, terms: &[String]) -> String {
    let Some((token, match_start)) = tokens_with_offsets(text)
        .into_iter()
        .find(|(token, _)| terms.contains(token))
    else {
        return crate::text::capped_line(text, SNIPPET_CHARS);
    };

    let sentence = sentence_start(text, match_start);
    let visible = SNIPPET_CHARS - 1;
    let lead = match_start.saturating_sub(sentence);
    let start = if lead + token.chars().count() <= visible {
        sentence
    } else {
        lead_in_start(text, match_start)
    };

    let window: String = text.chars().skip(start).collect();

    crate::text::capped_line(&window, SNIPPET_CHARS)
}

/// The char index just after the last sentence boundary before `offset`.
///
/// A boundary is a newline, or a `.`/`!`/`?` followed by a space. The delimiter
/// itself is not part of the snippet: the fragment starts at the sentence that
/// holds the match, not at the end of the one before it.
fn sentence_start(text: &str, offset: usize) -> usize {
    let chars: Vec<char> = text.chars().take(offset).collect();
    let mut start = 0;
    let mut index = 0;

    while index < chars.len() {
        if chars[index] == '\n' {
            start = index + 1;
        } else if matches!(chars[index], '.' | '!' | '?') && chars.get(index + 1) == Some(&' ') {
            start = index + 2;

            // The space is part of the delimiter, so skip it rather than reading
            // it as a separator on the next iteration.
            index += 1;
        }

        index += 1;
    }

    start
}

/// The nearest word boundary at most [`LEAD_IN_CHARS`] before the match.
///
/// The floor can land inside a word, and starting a snippet mid-word reads as a
/// typo, so the start advances to the next whitespace. The whitespace itself is
/// harmless: [`crate::text::capped_line`] trims it. The advance never passes the
/// match, so the term stays in the window even when the floor is very close to it.
fn lead_in_start(text: &str, offset: usize) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let mut start = offset.saturating_sub(LEAD_IN_CHARS);

    while start < offset && !chars[start].is_whitespace() {
        start += 1;
    }

    start
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The corpus tables, created and migrated exactly as `state::open` leaves them.
    fn database() -> Connection {
        let connection = Connection::open_in_memory().expect("in-memory database");
        store::init(&connection).expect("the corpus tables are created");
        store::migrate(&connection).expect("the embedding columns are added");
        connection
    }

    /// Seeds `demo` with one chunk per text, all listed as `moon.md`, numbered from
    /// one. The vectors are left `NULL`: the keyword path must not need them.
    fn seed(connection: &Connection, texts: &[&str]) {
        store::upsert_knowledge_base(
            connection,
            "demo",
            "docs",
            "2026-12-01T00:00:00Z",
            "stub",
            None,
        )
        .expect("the knowledge base is seeded");

        let document =
            store::upsert_document(connection, "demo", "moon.md").expect("the document is seeded");

        for (index, text) in texts.iter().enumerate() {
            store::insert_chunk(connection, document, index as i64 + 1, text, None)
                .expect("the chunk is seeded");
        }
    }

    fn terms(terms: &[&str]) -> Vec<String> {
        terms.iter().map(|term| (*term).to_owned()).collect()
    }

    fn search_in(connection: &Connection, query: &str, k: usize, min_score: f32) -> Vec<Hit> {
        super::search(connection, "demo", query, k, min_score).expect("the search answers")
    }

    fn citations(hits: &[Hit]) -> Vec<(String, i64)> {
        hits.iter()
            .map(|hit| (hit.document.clone(), hit.ordinal))
            .collect()
    }

    #[test]
    fn tokenizing_lowercases_and_drops_punctuation() {
        assert_eq!(
            tokenize("The Moon's perigee (closest approach) is 356,500 km!"),
            vec![
                "the", "moon", "s", "perigee", "closest", "approach", "is", "356", "500", "km"
            ]
        );
    }

    #[test]
    fn tokenizing_keeps_digits_and_folds_unicode_case() {
        assert_eq!(tokenize("Café 27.3 🦀 ÉTÉ"), vec!["café", "27", "3", "été"]);
    }

    #[test]
    fn a_repeated_query_word_is_one_term() {
        assert_eq!(
            tokenize("moon Moon MOON"),
            vec!["moon", "moon", "moon"],
            "the tokenizer keeps repeats; `distinct` is what collapses them"
        );
        assert_eq!(distinct(tokenize("moon Moon MOON")), vec!["moon"]);
    }

    #[test]
    fn a_punctuation_only_text_has_no_tokens() {
        assert!(tokenize("!?,.;:—").is_empty());
    }

    /// One of one term is full coverage, one of two is half, two of two is full.
    #[test]
    fn the_score_is_the_share_of_distinct_query_terms_found() {
        let connection = database();
        seed(
            &connection,
            &[
                "the Moon's perigee",
                "the Moon orbits Earth",
                "nothing here",
            ],
        );

        let one_of_one = search_in(&connection, "perigee", 5, 0.0);
        assert_eq!(one_of_one.len(), 1);
        assert_eq!(one_of_one[0].score, 1.0);

        let one_of_two = search_in(&connection, "perigee Earth", 5, 0.0);
        let scores: Vec<(String, f32)> = one_of_two
            .iter()
            .map(|hit| (hit.snippet.clone(), hit.score))
            .collect();
        assert_eq!(scores.len(), 2);
        assert!(
            scores.iter().all(|(_, score)| *score == 0.5),
            "scores: {scores:?}"
        );

        let two_of_two = search_in(&connection, "Moon Earth", 5, 0.0);
        assert_eq!(two_of_two.len(), 2);
        assert_eq!(two_of_two[0].score, 1.0);
        assert!(two_of_two[0].snippet.contains("orbits"));
        assert_eq!(two_of_two[1].score, 0.5);
    }

    #[test]
    fn a_higher_threshold_drops_partial_matches() {
        let connection = database();
        seed(
            &connection,
            &["the Moon's perigee", "the Moon orbits Earth"],
        );

        assert_eq!(search_in(&connection, "perigee Earth", 5, 0.0).len(), 2);
        assert!(search_in(&connection, "perigee Earth", 5, 0.6).is_empty());
        assert_eq!(search_in(&connection, "perigee Earth", 5, 0.5).len(), 2);
    }

    #[test]
    fn k_truncates_the_ranked_hits() {
        let connection = database();
        seed(
            &connection,
            &["the Moon's perigee", "the Moon orbits Earth"],
        );

        let hits = search_in(&connection, "Moon", 1, 0.0);

        assert_eq!(citations(&hits), vec![("moon.md".to_owned(), 1)]);
    }

    /// Equal scores fall to document path and then ordinal, the same comparator
    /// the vector path uses; the seed order is reversed so only the comparator can
    /// produce this order.
    #[test]
    fn equal_scores_rank_by_document_path_then_ordinal() {
        let connection = database();

        store::upsert_knowledge_base(
            &connection,
            "demo",
            "docs",
            "2026-12-01T00:00:00Z",
            "stub",
            None,
        )
        .expect("the knowledge base is seeded");

        for (path, ordinal, text) in [
            ("zeta.md", 2, "moon again"),
            ("alpha.md", 1, "moon first"),
            ("zeta.md", 1, "moon second"),
        ] {
            let document =
                store::upsert_document(&connection, "demo", path).expect("the document is seeded");
            store::insert_chunk(&connection, document, ordinal, text, None)
                .expect("the chunk is seeded");
        }

        let hits = search_in(&connection, "moon", 5, 0.0);

        assert_eq!(
            citations(&hits),
            vec![
                ("alpha.md".to_owned(), 1),
                ("zeta.md".to_owned(), 1),
                ("zeta.md".to_owned(), 2),
            ]
        );
    }

    #[test]
    fn a_query_with_no_tokens_has_no_hits() {
        let connection = database();
        seed(&connection, &["the Moon's perigee"]);

        assert!(search_in(&connection, "!?…", 5, 0.0).is_empty());
    }

    #[test]
    fn an_empty_corpus_has_no_hits() {
        let connection = database();
        seed(&connection, &[]);

        assert!(search_in(&connection, "moon", 5, 0.0).is_empty());
    }

    #[test]
    fn a_zero_k_reads_no_chunk() {
        let connection = database();
        seed(&connection, &["the Moon's perigee"]);

        assert!(search_in(&connection, "moon", 0, 0.0).is_empty());
    }

    #[test]
    fn an_unknown_knowledge_base_is_missing() {
        let connection = database();

        let error = super::search(&connection, "ghost", "moon", 5, 0.0)
            .expect_err("a name that is not there cannot answer");

        assert!(
            matches!(&error, RagError::MissingKnowledgeBase { name } if name == "ghost"),
            "error: {error:?}"
        );
    }

    /// The snippet starts at the sentence the match is in, not at the chunk.
    #[test]
    fn a_snippet_starts_at_the_sentence_that_holds_the_match() {
        assert_eq!(
            match_snippet(
                "First sentence. Second has perigee here. Third one.",
                &terms(&["perigee"])
            ),
            "Second has perigee here. Third one."
        );
    }

    #[test]
    fn a_newline_starts_the_sentence() {
        assert_eq!(
            match_snippet(
                "intro line\nThe perigee is 356,500 km.",
                &terms(&["perigee"])
            ),
            "The perigee is 356,500 km."
        );
    }

    /// A match in the middle of a sentence longer than the window still appears:
    /// the snippet falls back to a word boundary shortly before it.
    #[test]
    fn a_long_sentence_falls_back_to_a_word_boundary_before_the_match() {
        let text = format!("{}perigee {}", "word ".repeat(100), "tail ".repeat(100));
        let snippet = match_snippet(&text, &terms(&["perigee"]));

        assert!(snippet.contains("perigee"), "snippet: {snippet:?}");
        assert!(snippet.starts_with("word "), "snippet: {snippet:?}");
        assert_eq!(snippet.chars().count(), SNIPPET_CHARS);
        assert!(snippet.ends_with('…'), "snippet: {snippet:?}");
    }

    #[test]
    fn a_snippet_collapses_whitespace() {
        assert_eq!(
            match_snippet("The Moon\norbits\tEarth.", &terms(&["moon"])),
            "The Moon orbits Earth."
        );
    }

    #[test]
    fn a_long_snippet_is_capped_and_ends_with_an_ellipsis() {
        let text = format!("perigee {}", "a".repeat(200));
        let snippet = match_snippet(&text, &terms(&["perigee"]));

        assert_eq!(snippet.chars().count(), SNIPPET_CHARS);
        assert!(snippet.ends_with('…'), "snippet: {snippet:?}");
        assert!(snippet.starts_with("perigee"), "snippet: {snippet:?}");
    }

    /// Offsets are char indices, so a multi-byte prefix is skipped whole and the
    /// term survives the window.
    #[test]
    fn a_multibyte_text_is_sliced_on_a_character_boundary() {
        let text = format!("{} perigee", "🦀".repeat(200));
        let snippet = match_snippet(&text, &terms(&["perigee"]));

        assert_eq!(snippet, "perigee");
    }

    /// A match at the very start of the chunk keeps the chunk's own start.
    #[test]
    fn a_match_at_the_chunk_start_starts_the_snippet_there() {
        assert_eq!(
            match_snippet("perigee is 356,500 km.", &terms(&["perigee"])),
            "perigee is 356,500 km."
        );
    }

    /// A chunk with none of the terms still gets the vector path's chunk-start
    /// snippet, so no caller has to special-case it.
    #[test]
    fn a_text_without_a_wanted_term_falls_back_to_the_chunk_start() {
        assert_eq!(
            match_snippet("Bananas are yellow.", &terms(&["perigee"])),
            "Bananas are yellow."
        );
    }
}

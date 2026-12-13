//! The run-scoped `search_knowledge` tool.
//!
//! FR-704: a knowledge base is attachable to an agent as a tool, and the tool
//! returns cited chunks. The tool holds the state connection, the embedder and the
//! corpus name, so a run that has no `--corpus` never builds it — it is registered
//! by `kennel ask --corpus <name>` alone and is therefore absent from
//! [`crate::tools::registry`] and from `kennel tools list`.
//!
//! Retrieval is [`crate::rag::search::search_auto`], the same readiness-then-cosine-
//! then-keywords path `kennel search` takes by default. The tool does not rank
//! anything itself, so a citation it prints is a stored `Hit`'s document and
//! ordinal and cannot be invented: the model is told to cite what it is given, and
//! the only citation text that exists is the one this module renders.
//!
//! The line the model receives is not the ranked hit's snippet, though. A vector
//! hit's snippet starts at the chunk's first character, which is the right anchor
//! for one terminal line and the wrong one for evidence: `moon.md#2` begins with a
//! paragraph about surface temperature, so its first 160 characters can hide the
//! very sentence that answers the query. The tool's job is evidence the model can
//! cite from, so each hit's full chunk is read back and re-snippeted around the
//! query term it matched ([`anchor`]). `kennel search` keeps its own anchors: this
//! is the tool's contract, not a change to the search contract.

use rusqlite::Connection;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::context::ExecutionContext;
use crate::rag::{self, Embedder, Hit, keyword, store};
use crate::tool::{Tool, ToolError, tool_definition};

const NAME: &str = "search_knowledge";
const DESCRIPTION: &str = "Search the attached knowledge base and return cited chunks";

/// What the model receives when the corpus has nothing for the query. One exact
/// word, so an unrelated question is an answer and not an empty observation.
const NO_HITS: &str = "no hits";

/// The argument struct is the schema: `query` is required and `k` is optional, so
/// the definition on the wire is derived from these two fields and never written
/// by hand.
#[derive(Deserialize, JsonSchema)]
pub struct SearchKnowledgeArgs {
    pub query: String,
    /// How many chunks to return. Absent means [`rag::DEFAULT_K`]; `0` returns no
    /// hits, matching `kennel search --k`.
    pub k: Option<u32>,
}

/// One knowledge base, reachable from inside a run.
pub struct SearchKnowledge {
    connection: Connection,
    embedder: Embedder,
    corpus: String,
}

impl SearchKnowledge {
    /// The three things a query needs: the state file to read, the client that
    /// embeds the query with the corpus's model, and the name to cite.
    pub fn new(connection: Connection, embedder: Embedder, corpus: impl Into<String>) -> Self {
        SearchKnowledge {
            connection,
            embedder,
            corpus: corpus.into(),
        }
    }
}

impl Tool for SearchKnowledge {
    fn name(&self) -> &str {
        NAME
    }

    fn description(&self) -> &str {
        DESCRIPTION
    }

    fn definition(&self) -> Value {
        tool_definition::<SearchKnowledgeArgs>(NAME, DESCRIPTION)
    }

    fn run(&self, _ctx: &ExecutionContext, args: &Value) -> Result<String, ToolError> {
        let SearchKnowledgeArgs { query, k } =
            serde_json::from_value(args.clone()).map_err(|error| ToolError::InvalidArguments {
                message: error.to_string(),
            })?;

        // A blank query has nothing to look for, and embedding it would spend a
        // provider call to say so.
        if query.trim().is_empty() {
            return Err(ToolError::InvalidArguments {
                message: "query cannot be empty".to_owned(),
            });
        }

        let k = k.map(|k| k as usize).unwrap_or(rag::DEFAULT_K);
        let hits = rag::search::search_auto(
            &self.connection,
            &self.embedder,
            &self.corpus,
            &query,
            k,
            rag::DEFAULT_MIN_SCORE,
        )
        .map_err(|error| ToolError::Evaluation {
            message: error.to_string(),
        })?;

        let terms = keyword::tokenize(&query);

        Ok(render(&self.connection, &self.corpus, &hits, &terms))
    }
}

/// One hit per line as `<document>#<ordinal>: <snippet>`, and exactly [`NO_HITS`]
/// when there is none — a citation the model can copy, never a paraphrase.
fn render(connection: &Connection, corpus: &str, hits: &[Hit], terms: &[String]) -> String {
    if hits.is_empty() {
        return NO_HITS.to_owned();
    }

    hits.iter()
        .map(|hit| {
            format!(
                "{}#{}: {}",
                hit.document,
                hit.ordinal,
                evidence(connection, corpus, hit, terms)
            )
        })
        .collect::<Vec<String>>()
        .join("\n")
}

/// One hit's snippet: re-anchored on the chunk's own text when it can be, the
/// ranked snippet otherwise.
///
/// The whole chunk is read back because [`Hit::snippet`] is the vector path's
/// chunk-start window, and a chunk's first characters need not be the ones that
/// answered the query. A corpus row that is not there any more, a state read that
/// fails, or a chunk holding none of the query's terms all fall back to the ranked
/// snippet: the line must still exist, and a citation is never dropped because its
/// evidence could not be re-anchored.
fn evidence(connection: &Connection, corpus: &str, hit: &Hit, terms: &[String]) -> String {
    let text = store::chunk_text(connection, corpus, &hit.document, hit.ordinal)
        .ok()
        .flatten();

    text.as_deref()
        .and_then(|text| anchor(text, terms))
        .unwrap_or_else(|| hit.snippet.clone())
}

/// The snippet of `text` centred on the query term it matched, or `None` when it
/// holds none.
///
/// The anchored term is the **longest** query term present in the chunk, in
/// characters, with ties keeping query order. That is a cheap specificity proxy: a
/// stop word like `the`, `is` or `at` is short and would centre the window on a
/// sentence that says nothing, while `perigee`, `distance` and `supermoon` are not.
/// The cap, the whitespace collapse and the sentence/word-boundary choice are
/// [`keyword::match_snippet`]'s, so this snippet is the keyword path's shape with
/// one term instead of the whole query.
fn anchor(text: &str, terms: &[String]) -> Option<String> {
    let tokens = keyword::tokenize(text);
    let mut chosen: Option<&String> = None;

    for term in terms {
        if !tokens.contains(term) {
            continue;
        }

        if chosen.is_none_or(|chosen| term.chars().count() > chosen.chars().count()) {
            chosen = Some(term);
        }
    }

    let term = chosen?;

    Some(keyword::match_snippet(text, std::slice::from_ref(term)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DEFAULT_BASE_URL, DEFAULT_EMBEDDING_MODEL, EmbeddingConfig};
    use crate::rag::store;

    fn hit(document: &str, ordinal: i64, snippet: &str) -> Hit {
        Hit {
            score: 1.0,
            document: document.to_owned(),
            ordinal,
            snippet: snippet.to_owned(),
        }
    }

    fn tracker() -> SearchKnowledge {
        let connection = Connection::open_in_memory().expect("in-memory database");
        store::init(&connection).expect("the corpus tables are created");
        store::migrate(&connection).expect("the embedding columns are added");

        SearchKnowledge::new(connection, embedder(), "demo")
    }

    /// The client is built but never called by the tests below: a corpus with no
    /// pinned model has nothing to embed.
    fn embedder() -> Embedder {
        Embedder::new(&EmbeddingConfig {
            base_url: DEFAULT_BASE_URL.to_owned(),
            api_key: "test".to_owned(),
            embedding_model: DEFAULT_EMBEDDING_MODEL.to_owned(),
        })
        .expect("the client is built")
    }

    /// The definition is the derived one: the argument struct is the schema, so
    /// there is no hand-written JSON to drift from it.
    #[test]
    fn the_definition_is_derived_from_the_argument_struct() {
        let definition = tracker().definition();
        let parameters = &definition["function"]["parameters"];

        assert_eq!(definition["function"]["name"], "search_knowledge");
        assert_eq!(parameters["type"], "object");
        assert_eq!(parameters["required"], serde_json::json!(["query"]));
        assert_eq!(parameters["properties"]["query"]["type"], "string");
        assert!(
            parameters["properties"].get("k").is_some(),
            "k is optional but still has to be described: {parameters}"
        );
    }

    /// The corpus `tracker` builds, with one stored chunk per `(document, ordinal,
    /// text)` so the re-snippet has the whole chunk to read.
    fn seeded(chunks: &[(&str, i64, &str)]) -> SearchKnowledge {
        let tool = tracker();

        store::upsert_knowledge_base(
            &tool.connection,
            "demo",
            "corpus",
            "2026-12-01T00:00:00Z",
            "stub",
            None,
        )
        .expect("the knowledge base is seeded");

        for (document, ordinal, text) in chunks {
            let id = store::upsert_document(&tool.connection, "demo", document)
                .expect("the document is seeded");
            store::insert_chunk(&tool.connection, id, *ordinal, text, None)
                .expect("the chunk is seeded");
        }

        tool
    }

    fn terms(terms: &[&str]) -> Vec<String> {
        terms.iter().map(|term| (*term).to_owned()).collect()
    }

    #[test]
    fn one_hit_is_one_line_with_its_citation() {
        let tool = seeded(&[("moon.md", 1, "The Moon's perigee is 356,500 km.")]);
        let hits = [hit("moon.md", 1, "the ranked chunk-start snippet")];

        assert_eq!(
            render(&tool.connection, "demo", &hits, &terms(&["perigee"])),
            "moon.md#1: The Moon's perigee is 356,500 km."
        );
    }

    #[test]
    fn every_hit_is_its_own_line_in_the_order_it_ranked() {
        let tool = seeded(&[
            ("moon.md", 2, "The Moon's perigee is 356,500 km."),
            ("planets.csv", 7, "the Moon is a natural satellite."),
        ]);
        let hits = [
            hit("moon.md", 2, "the ranked chunk-start snippet"),
            hit("planets.csv", 7, "the ranked chunk-start snippet"),
        ];

        assert_eq!(
            render(&tool.connection, "demo", &hits, &terms(&["perigee"])),
            "moon.md#2: The Moon's perigee is 356,500 km.\n\
             planets.csv#7: the ranked chunk-start snippet"
        );
    }

    #[test]
    fn no_hits_is_the_exact_word() {
        let tool = tracker();

        assert_eq!(
            render(&tool.connection, "demo", &[], &terms(&["moon"])),
            "no hits"
        );
    }

    /// The evidence is the sentence holding the term, not the chunk's opening: a
    /// short stop word early in the chunk must not win the anchor.
    #[test]
    fn the_anchor_is_the_longest_matched_term_not_the_first_short_one() {
        let text = "The surface swings from 120 degrees in daylight. \
                    The Moon's perigee is 356,500 km.";

        let snippet = anchor(text, &terms(&["the", "perigee"])).expect("the chunk holds a term");

        assert!(
            snippet.starts_with("The Moon's perigee"),
            "snippet: {snippet:?}"
        );
        assert!(snippet.contains("356,500"), "snippet: {snippet:?}");
    }

    /// Equal lengths fall back to query order, so the choice is deterministic.
    #[test]
    fn equal_length_terms_keep_the_query_order() {
        let text = "First sentence has alpha. Second sentence has bravo.";

        let snippet = anchor(text, &terms(&["bravo", "alpha"])).expect("the chunk holds a term");

        assert!(
            snippet.starts_with("Second sentence has bravo"),
            "snippet: {snippet:?}"
        );
    }

    /// A chunk holding none of the query's terms has no anchor, so the ranked
    /// snippet stands: the line is never dropped for want of evidence.
    #[test]
    fn a_chunk_with_no_query_term_has_no_anchor() {
        assert_eq!(anchor("Bananas are yellow.", &terms(&["perigee"])), None);
    }

    #[test]
    fn a_chunk_with_no_query_term_keeps_the_ranked_snippet() {
        let tool = seeded(&[("fruit.txt", 1, "Bananas are yellow.")]);
        let hits = [hit("fruit.txt", 1, "the ranked chunk-start snippet")];

        assert_eq!(
            render(&tool.connection, "demo", &hits, &terms(&["perigee"])),
            "fruit.txt#1: the ranked chunk-start snippet"
        );
    }

    /// A citation the state file no longer holds keeps its ranked snippet rather
    /// than turning the tool result into an error.
    #[test]
    fn a_citation_that_is_not_stored_keeps_the_ranked_snippet() {
        let tool = seeded(&[]);
        let hits = [hit("gone.md", 3, "the ranked chunk-start snippet")];

        assert_eq!(
            render(&tool.connection, "demo", &hits, &terms(&["perigee"])),
            "gone.md#3: the ranked chunk-start snippet"
        );
    }

    /// A corpus with no pinned model is idle: the tool answers `no hits` without
    /// an embedding request, which is what lets this test run with no provider.
    #[test]
    fn an_idle_corpus_answers_no_hits() {
        let tool = tracker();

        store::upsert_knowledge_base(
            &tool.connection,
            "demo",
            "corpus",
            "2026-12-01T00:00:00Z",
            "",
            None,
        )
        .expect("the knowledge base is seeded");
        tool.connection
            .execute("UPDATE knowledge_bases SET embedding_model = NULL", [])
            .expect("a corpus from before embeddings");

        let result = tool
            .run(
                &ExecutionContext::new("test"),
                &serde_json::json!({ "query": "Moon perigee" }),
            )
            .expect("an idle corpus is an answer");

        assert_eq!(result, "no hits");
    }

    #[test]
    fn a_blank_query_is_invalid_arguments() {
        let tool = tracker();

        for query in ["", " ", "\t\n"] {
            match tool.run(
                &ExecutionContext::new("test"),
                &serde_json::json!({ "query": query }),
            ) {
                Err(ToolError::InvalidArguments { message }) => {
                    assert!(message.contains("query"), "message: {message}");
                }
                other => panic!("expected an invalid-arguments error for {query:?}, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_missing_query_or_bad_json_is_invalid_arguments() {
        let tool = tracker();

        for args in [serde_json::json!({}), serde_json::json!({ "query": 7 })] {
            assert!(matches!(
                tool.run(&ExecutionContext::new("test"), &args),
                Err(ToolError::InvalidArguments { .. })
            ));
        }
    }
}

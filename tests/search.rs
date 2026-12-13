//! End-to-end checks of `kennel search`: embedding, cosine ranking, the
//! threshold, the top-k cut, the citation format, the batch cap and the keyword
//! mode with its automatic fallback.
//!
//! Every child runs from the repository root with its own `KENNEL_STATE_DIR` and
//! is pointed at a stub `/embeddings` endpoint whose vectors are a function of
//! the input text, so the ranking is fixed by this file rather than by a real
//! provider. No test needs a key or a network; the keyword tests go further and
//! assert that no request is made at all.

use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

use mockito::{Matcher, ServerGuard};
use serde_json::{Value, json};
use tempfile::TempDir;

/// The vectors the stub answers. A query is embedded with the same function as a
/// chunk, so the fixed values are what make three known chunks rank in a known
/// order: `perigee` scores 0.99 against the query, `orbits` 0.80, and the
/// unrelated document 0.00. Any other query — the unrelated one — scores at most
/// 0.00 against all three, which is below the 0.35 threshold.
fn vector_for(text: &str) -> Vec<f32> {
    if text == "moon perigee" {
        vec![1.0, 0.0, 0.0]
    } else if text.contains("perigee") {
        vec![0.9, 0.1, 0.0]
    } else if text.contains("orbits") {
        vec![0.8, 0.6, 0.0]
    } else if text.contains("Bananas") {
        vec![0.0, 0.0, 1.0]
    } else {
        vec![0.0, -1.0, 0.0]
    }
}

/// A stub endpoint that answers `vector_for` for each input, and optionally
/// records how many inputs each request carried.
fn stub(sizes: Option<Arc<Mutex<Vec<usize>>>>) -> ServerGuard {
    stub_with(sizes, vector_for)
}

/// The same stub with a caller-supplied vector function, so a test can make every
/// chunk tie or change the vector length between two ingests.
fn stub_with(
    sizes: Option<Arc<Mutex<Vec<usize>>>>,
    vector_for: fn(&str) -> Vec<f32>,
) -> ServerGuard {
    let mut server = mockito::Server::new();

    server
        .mock("POST", "/embeddings")
        .with_body_from_request(move |request| {
            let body = request
                .body()
                .expect("the stub reads the request body")
                .clone();
            let parsed: Value = serde_json::from_slice(&body).expect("the request body is JSON");
            let inputs = parsed
                .get("input")
                .and_then(|input| input.as_array())
                .expect("the request carries an input list");

            if let Some(sizes) = &sizes {
                sizes
                    .lock()
                    .expect("the request log is not poisoned")
                    .push(inputs.len());
            }

            let data: Vec<Value> = inputs
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    let text = input.as_str().expect("each input is a string");
                    json!({"index": index, "embedding": vector_for(text)})
                })
                .collect();

            serde_json::to_vec(&json!({ "data": data })).expect("the stub body serializes")
        })
        .create();

    server
}

fn workspace() -> TempDir {
    tempfile::tempdir().expect("failed to create a temp directory")
}

/// Three documents, one chunk each: two about the Moon and one unrelated, so a
/// query about the Moon has one clear first hit, one second and one below the
/// threshold.
fn corpus() -> TempDir {
    let directory = workspace();

    std::fs::write(
        directory.path().join("perigee.txt"),
        "The Moon's perigee is 356,500 km.",
    )
    .expect("the perigee fixture is written");
    std::fs::write(directory.path().join("orbit.txt"), "The Moon orbits Earth.")
        .expect("the orbit fixture is written");
    std::fs::write(directory.path().join("fruit.txt"), "Bananas are yellow.")
        .expect("the fruit fixture is written");

    directory
}

/// The binary, run from the repository root, with an isolated state directory and
/// the stub as the provider.
fn kennel(state: &TempDir, server: &ServerGuard) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("KENNEL_STATE_DIR", state.path().join("state"))
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model")
        .env_remove("KENNEL_EMBEDDING_MODEL");
    command
}

/// A child with no provider configuration at all: the three names a provider
/// needs are removed, and the working directory is the temp directory so the
/// repository's `.env` cannot supply them either. A command that still answers
/// therefore cannot have needed a key.
fn kennel_without_provider(state: &TempDir) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .current_dir(state.path())
        .env("KENNEL_STATE_DIR", state.path().join("state"))
        .env_remove("KENNEL_API_KEY")
        .env_remove("KENNEL_BASE_URL")
        .env_remove("KENNEL_MODEL")
        .env_remove("KENNEL_EMBEDDING_MODEL");
    command
}

/// A child with the stub provider and a key, but no chat model. It runs inside the
/// temp directory for the same reason as [`kennel_without_provider`]: a repository
/// `.env` would otherwise supply the very variable the test removes.
fn kennel_without_chat_model(state: &TempDir, server: &ServerGuard) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .current_dir(state.path())
        .env("KENNEL_STATE_DIR", state.path().join("state"))
        .env("KENNEL_BASE_URL", server.url())
        .env("KENNEL_API_KEY", "test")
        .env_remove("KENNEL_MODEL")
        .env_remove("KENNEL_EMBEDDING_MODEL");
    command
}

/// The v0.4-01 schema, before T-v04-02 added the embedding columns. Written by the
/// test rather than by the binary, so what is migrated is the file a user already
/// has.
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

/// A state file as v0.4-01 left it: one knowledge base with no embedding model and
/// one chunk with no vector.
fn write_v0_4_01_state(state: &TempDir) {
    std::fs::create_dir_all(state.path().join("state")).expect("the state directory is created");

    let connection = rusqlite::Connection::open(state_file(state)).expect("the old file opens");
    connection
        .execute_batch(V0_4_01_SCHEMA)
        .expect("the old schema is written");
    connection
        .execute_batch(
            "INSERT INTO knowledge_bases (name, root, created_at)
             VALUES ('old', 'docs', '2026-12-01T00:00:00Z');
             INSERT INTO documents (kb, path) VALUES ('old', 'notes.md');
             INSERT INTO chunks (document_id, ordinal, text)
             VALUES (1, 1, 'text from before embeddings');",
        )
        .expect("the old rows are written");
}

fn run(command: &mut Command) -> Output {
    command.output().expect("failed to run the kennel binary")
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is not UTF-8")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is not UTF-8")
}

fn state_file(state: &TempDir) -> std::path::PathBuf {
    state.path().join("state").join("state.sqlite3")
}

fn connect(state: &TempDir) -> rusqlite::Connection {
    rusqlite::Connection::open(state_file(state)).expect("the state file opens")
}

/// Ingests the three-document fixture and asserts the add itself succeeded, so a
/// later failure is about search and not about ingest.
fn ingest(state: &TempDir, server: &ServerGuard) {
    let directory = corpus();
    let path = directory.path().to_string_lossy().into_owned();
    let added = run(kennel(state, server).args(["corpus", "add", &path, "--name", "demo"]));

    assert!(added.status.success(), "ingest exit: {}", added.status);
    assert_eq!(
        stdout(&added),
        "demo: 3 documents, 3 chunks (size=800 overlap=100)\n"
    );
}

#[test]
fn search_ranks_the_chunks_and_prints_the_exact_lines() {
    let state = workspace();
    let server = stub(None);
    ingest(&state, &server);

    let searched =
        run(kennel(&state, &server).args(["search", "moon perigee", "--corpus", "demo"]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "0.99  perigee.txt#1  The Moon's perigee is 356,500 km.\n\
         0.80  orbit.txt#1    The Moon orbits Earth.\n"
    );
    assert_eq!(stderr(&searched), "");
}

/// Equal scores are ordered by document path and then by ordinal, so `alpha.md`
/// comes before `zeta.md` and `zeta.md#1` before `zeta.md#2` even though they all
/// score 1.00. The comparator itself is pinned by a unit test in
/// `src/rag/search.rs`, because SQL's scan order need not be the printed order.
#[test]
fn equal_scores_are_ordered_by_document_path_then_ordinal() {
    let state = workspace();
    let server = stub_with(None, |_| vec![1.0, 0.0]);
    let directory = workspace();

    std::fs::write(directory.path().join("alpha.md"), "alpha one")
        .expect("the alpha fixture is written");
    std::fs::write(directory.path().join("zeta.md"), "z".repeat(20))
        .expect("the zeta fixture is written");

    for document in ["zeta.md", "alpha.md"] {
        let path = directory
            .path()
            .join(document)
            .to_string_lossy()
            .into_owned();
        let added = run(kennel(&state, &server).args([
            "corpus",
            "add",
            &path,
            "--name",
            "demo",
            "--size",
            "10",
            "--overlap",
            "0",
        ]));

        assert!(
            added.status.success(),
            "{document} exit: {} stderr: {}",
            added.status,
            stderr(&added)
        );
    }

    let searched = run(kennel(&state, &server).args(["search", "anything", "--corpus", "demo"]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "1.00  alpha.md#1  alpha one\n\
         1.00  zeta.md#1   zzzzzzzzzz\n\
         1.00  zeta.md#2   zzzzzzzzzz\n"
    );
}

#[test]
fn min_score_cuts_the_lower_hit() {
    let state = workspace();
    let server = stub(None);
    ingest(&state, &server);

    let searched = run(kennel(&state, &server).args([
        "search",
        "moon perigee",
        "--corpus",
        "demo",
        "--min-score",
        "0.9",
    ]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "0.99  perigee.txt#1  The Moon's perigee is 356,500 km.\n"
    );
    assert_eq!(stderr(&searched), "");
}

#[test]
fn k_truncates_to_the_highest_scores() {
    let state = workspace();
    let server = stub(None);
    ingest(&state, &server);

    let searched = run(kennel(&state, &server).args([
        "search",
        "moon perigee",
        "--corpus",
        "demo",
        "--k",
        "1",
    ]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "0.99  perigee.txt#1  The Moon's perigee is 356,500 km.\n"
    );
}

/// A query with no chunk above the threshold is a successful answer that prints
/// nothing — not an error, and not a blank line.
#[test]
fn an_unrelated_query_prints_nothing_and_exits_0() {
    let state = workspace();
    let server = stub(None);
    ingest(&state, &server);

    let searched =
        run(kennel(&state, &server).args(["search", "unrelated tofu", "--corpus", "demo"]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(stdout(&searched), "");
    assert_eq!(stderr(&searched), "");
}

/// `--mode keyword` answers from the chunk text alone: one exact line, with the
/// sentence that holds the term, and no embedding request for the query.
#[test]
fn keyword_mode_prints_the_matching_chunk_without_an_embedding_request() {
    let state = workspace();
    let add_server = stub(None);
    ingest(&state, &add_server);

    let mut server = mockito::Server::new();
    let query = server.mock("POST", "/embeddings").expect(0).create();

    let searched = run(kennel(&state, &server)
        .args(["search", "perigee", "--corpus", "demo", "--mode", "keyword"]));

    query.assert();
    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "1.00  perigee.txt#1  The Moon's perigee is 356,500 km.\n"
    );
    assert_eq!(stderr(&searched), "");
}

/// Keyword mode resolves no config at all, so a corpus ingested before embeddings
/// existed — no model, no vectors — answers offline. The stub's URL is set and no
/// key is: a request would be both visible and impossible.
#[test]
fn keyword_mode_needs_no_provider_and_queries_a_legacy_corpus() {
    let state = workspace();
    write_v0_4_01_state(&state);

    let mut server = mockito::Server::new();
    let mock = server.mock("POST", "/embeddings").expect(0).create();

    let searched = run(kennel_without_provider(&state)
        .env("KENNEL_BASE_URL", server.url())
        .args(["search", "before", "--corpus", "old", "--mode", "keyword"]));

    mock.assert();
    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "1.00  notes.md#1  text from before embeddings\n"
    );
    assert_eq!(stderr(&searched), "");
}

/// The fallback fires for a vector-ready corpus whose every score is below the
/// threshold. `Earth` is in `orbit.txt`, but `vector_for` gives the query
/// `[0, -1, 0]`, which scores negative against every stored vector — so only the
/// keyword path can answer.
#[test]
fn auto_falls_back_to_keywords_when_no_vector_clears_the_threshold() {
    let state = workspace();
    let server = stub(None);
    ingest(&state, &server);

    let searched = run(kennel(&state, &server).args(["search", "Earth", "--corpus", "demo"]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "1.00  orbit.txt#1  The Moon orbits Earth.\n"
    );
    assert_eq!(stderr(&searched), "");
}

/// A vector hit means the fallback does not run. `orbits` ranks two chunks on
/// cosine (1.00 and 0.86) while only one chunk holds the word, so the two printed
/// lines can only be the vector answer.
#[test]
fn auto_does_not_fall_back_when_a_vector_hit_exists() {
    let state = workspace();
    let server = stub(None);
    ingest(&state, &server);

    let searched = run(kennel(&state, &server).args(["search", "orbits", "--corpus", "demo"]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "1.00  orbit.txt#1    The Moon orbits Earth.\n\
         0.86  perigee.txt#1  The Moon's perigee is 356,500 km.\n"
    );
    assert_eq!(stderr(&searched), "");
}

/// Covered terms are the score, so two of three chunks are half-covered by a
/// two-word query and `--k`/`--min-score` cut exactly as they do on cosine: the
/// same tie order, the same threshold, one contract for both modes.
#[test]
fn keyword_mode_applies_k_and_min_score() {
    let state = workspace();
    let server = stub(None);
    ingest(&state, &server);

    let partial = run(kennel(&state, &server).args([
        "search",
        "Moon yellow",
        "--corpus",
        "demo",
        "--mode",
        "keyword",
    ]));

    assert!(partial.status.success(), "exit: {}", partial.status);
    assert_eq!(
        stdout(&partial),
        "0.50  fruit.txt#1    Bananas are yellow.\n\
         0.50  orbit.txt#1    The Moon orbits Earth.\n\
         0.50  perigee.txt#1  The Moon's perigee is 356,500 km.\n"
    );

    let truncated = run(kennel(&state, &server).args([
        "search", "Moon", "--corpus", "demo", "--mode", "keyword", "--k", "1",
    ]));

    assert!(truncated.status.success(), "exit: {}", truncated.status);
    assert_eq!(
        stdout(&truncated),
        "1.00  orbit.txt#1  The Moon orbits Earth.\n"
    );

    let cut = run(kennel(&state, &server).args([
        "search",
        "Moon yellow",
        "--corpus",
        "demo",
        "--mode",
        "keyword",
        "--min-score",
        "0.6",
    ]));

    assert!(cut.status.success(), "exit: {}", cut.status);
    assert_eq!(stdout(&cut), "");
    assert_eq!(stderr(&cut), "");
}

/// Keyword mode shares the missing-corpus answer, and reaches it with no provider
/// configured: the name is read from the state path, not from the config.
#[test]
fn a_missing_corpus_in_keyword_mode_is_the_same_error() {
    let state = workspace();

    let searched = run(kennel_without_provider(&state)
        .args(["search", "moon", "--corpus", "ghost", "--mode", "keyword"]));

    assert_eq!(searched.status.code(), Some(1), "exit: {}", searched.status);
    assert_eq!(stdout(&searched), "");
    assert_eq!(
        stderr(&searched),
        "error: knowledge base 'ghost' does not exist\n"
    );
    assert!(
        !state_file(&state).exists(),
        "a missing corpus in keyword mode created a state file"
    );
}

/// `search` shares `corpus remove`'s policy: a name that cannot exist is an error
/// and the state file is not created just to report it.
#[test]
fn a_missing_corpus_exits_1_and_creates_no_state_file() {
    let state = workspace();
    let server = stub(None);

    let searched = run(kennel(&state, &server).args(["search", "moon", "--corpus", "ghost"]));

    assert_eq!(searched.status.code(), Some(1), "exit: {}", searched.status);
    assert_eq!(stdout(&searched), "");
    assert_eq!(
        stderr(&searched),
        "error: knowledge base 'ghost' does not exist\n"
    );
    assert!(
        !state_file(&state).exists(),
        "search created a state file it did not need"
    );
}

/// The missing-corpus answer needs nothing but the state path, so it must not ask
/// for a provider: with no key, no base URL and no model set, the command still
/// names the knowledge base and exits 1.
#[test]
fn a_missing_corpus_needs_no_key_to_say_so() {
    let state = workspace();

    let searched =
        run(kennel_without_provider(&state).args(["search", "moon", "--corpus", "ghost"]));

    assert_eq!(searched.status.code(), Some(1), "exit: {}", searched.status);
    assert_eq!(stdout(&searched), "");
    assert_eq!(
        stderr(&searched),
        "error: knowledge base 'ghost' does not exist\n"
    );
    assert!(
        !state_file(&state).exists(),
        "search created a state file it did not need"
    );
}

/// A corpus that was never embedded has no model to embed the query with, so it
/// answers no hits before the config is resolved. With no key that is the only way
/// this can exit 0, and the stub watching for zero requests proves it made none.
#[test]
fn an_unembedded_corpus_answers_no_hits_without_a_key_or_a_request() {
    let state = workspace();
    write_v0_4_01_state(&state);

    let mut server = mockito::Server::new();
    let mock = server.mock("POST", "/embeddings").expect(0).create();

    let searched = run(kennel_without_provider(&state)
        .env("KENNEL_BASE_URL", server.url())
        .args(["search", "moon", "--corpus", "old"]));

    mock.assert();
    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(stdout(&searched), "");
    assert_eq!(stderr(&searched), "");
}

/// The batch cap is 64 inputs per request, so 65 chunks need two requests and no
/// request may exceed the cap. Chunks are 10 characters and non-overlapping, so
/// one 650-character document produces exactly 65 of them.
#[test]
fn sixty_five_chunks_are_embedded_in_two_requests_of_at_most_the_cap() {
    let state = workspace();
    let sizes = Arc::new(Mutex::new(Vec::new()));
    let server = stub(Some(Arc::clone(&sizes)));
    let directory = workspace();
    let path = directory.path().join("long.txt");
    std::fs::write(&path, "a".repeat(650)).expect("the long fixture is written");
    let path = path.to_string_lossy().into_owned();

    let added = run(kennel(&state, &server).args([
        "corpus",
        "add",
        &path,
        "--name",
        "batch",
        "--size",
        "10",
        "--overlap",
        "0",
    ]));

    assert!(added.status.success(), "exit: {}", added.status);
    assert_eq!(
        stdout(&added),
        "batch: 1 documents, 65 chunks (size=10 overlap=0)\n"
    );

    let sizes = sizes.lock().expect("the request log reads").clone();

    assert_eq!(sizes, vec![64, 1], "requests carried {sizes:?} inputs");
    assert!(
        sizes.iter().all(|size| *size <= 64),
        "a request exceeded the cap: {sizes:?}"
    );
}

/// The corpus's stored model wins: `--embedding-model` names it once, and a later
/// add with another model is refused with both names and the `corpus remove` way
/// out. Re-adding with the same model is allowed and prints the same line.
#[test]
fn an_embedding_model_mismatch_names_both_models() {
    let state = workspace();
    let server = stub(None);
    let directory = corpus();
    let path = directory.path().to_string_lossy().into_owned();

    let first = run(kennel(&state, &server).args([
        "corpus",
        "add",
        &path,
        "--name",
        "demo",
        "--embedding-model",
        "custom-model",
    ]));
    assert!(first.status.success(), "exit: {}", first.status);

    let mismatched = run(kennel(&state, &server).args([
        "corpus",
        "add",
        &path,
        "--name",
        "demo",
        "--embedding-model",
        "other-model",
    ]));

    assert_eq!(
        mismatched.status.code(),
        Some(1),
        "exit: {}",
        mismatched.status
    );
    assert_eq!(stdout(&mismatched), "");

    let stderr = stderr(&mismatched);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(stderr.contains("'demo'"), "stderr: {stderr:?}");
    assert!(stderr.contains("custom-model"), "stderr: {stderr:?}");
    assert!(stderr.contains("other-model"), "stderr: {stderr:?}");
    assert!(stderr.contains("corpus remove demo"), "stderr: {stderr:?}");

    let again = run(kennel(&state, &server).args([
        "corpus",
        "add",
        &path,
        "--name",
        "demo",
        "--embedding-model",
        "custom-model",
    ]));

    assert!(again.status.success(), "exit: {}", again.status);
    assert_eq!(
        stdout(&again),
        "demo: 3 documents, 3 chunks (size=800 overlap=100)\n"
    );
}

/// The vector length can only be compared after the provider answers, so a corpus
/// that changes length is refused inside the write transaction, before any row is
/// written: both numbers are named, and the stored `dimensions` and chunk rows are
/// left as they were.
#[test]
fn a_changed_vector_length_is_refused_and_leaves_the_corpus_unchanged() {
    let state = workspace();
    let directory = corpus();
    let path = directory.path().to_string_lossy().into_owned();
    let three = stub(None);
    let five = stub_with(None, |_| vec![0.5; 5]);

    let first = run(kennel(&state, &three).args(["corpus", "add", &path, "--name", "demo"]));
    assert!(first.status.success(), "exit: {}", first.status);

    let second = run(kennel(&state, &five).args(["corpus", "add", &path, "--name", "demo"]));

    assert_eq!(second.status.code(), Some(1), "exit: {}", second.status);
    assert_eq!(stdout(&second), "");
    assert_eq!(
        stderr(&second),
        "error: knowledge base 'demo' stores 3-dimensional vectors, but this model produced 5; \
         remove it with 'corpus remove demo' to switch models\n"
    );

    let connection = connect(&state);
    let dimensions: i64 = connection
        .query_row(
            "SELECT dimensions FROM knowledge_bases WHERE name = 'demo'",
            [],
            |row| row.get(0),
        )
        .expect("the dimensions read");
    let chunks: i64 = connection
        .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))
        .expect("the chunk count reads");

    assert_eq!(dimensions, 3, "the failed add rewrote the stored length");
    assert_eq!(chunks, 3, "the failed add changed the stored chunks");
}

/// The model resolves like every other config field: the flag first, then
/// `KENNEL_EMBEDDING_MODEL`. Here the environment names the corpus's model, and a
/// later flag is refused for differing from it — which is what proves the
/// environment value reached the ingest.
#[test]
fn the_embedding_model_resolves_from_the_environment_when_the_flag_is_absent() {
    let state = workspace();
    let server = stub(None);
    let directory = corpus();
    let path = directory.path().to_string_lossy().into_owned();

    let added = run(kennel(&state, &server)
        .env("KENNEL_EMBEDDING_MODEL", "env-model")
        .args(["corpus", "add", &path, "--name", "demo"]));
    assert!(added.status.success(), "exit: {}", added.status);

    let mismatched = run(kennel(&state, &server).args([
        "corpus",
        "add",
        &path,
        "--name",
        "demo",
        "--embedding-model",
        "flag-model",
    ]));

    assert_eq!(
        mismatched.status.code(),
        Some(1),
        "exit: {}",
        mismatched.status
    );

    let stderr = stderr(&mismatched);
    assert!(stderr.contains("env-model"), "stderr: {stderr:?}");
    assert!(stderr.contains("flag-model"), "stderr: {stderr:?}");
}

/// Neither embedding command names a chat model, so `KENNEL_MODEL` is not
/// required: a corpus ingests and answers through the stub with it absent. The
/// child runs inside the temp directory, so the repository's `.env` cannot supply
/// the variable this test proves unnecessary.
#[test]
fn add_and_search_need_no_chat_model() {
    let state = workspace();
    let server = stub(None);
    let directory = corpus();
    let path = directory.path().to_string_lossy().into_owned();

    let added =
        run(kennel_without_chat_model(&state, &server)
            .args(["corpus", "add", &path, "--name", "demo"]));

    assert!(
        added.status.success(),
        "ingest exit: {} stderr: {}",
        added.status,
        stderr(&added)
    );
    assert_eq!(
        stdout(&added),
        "demo: 3 documents, 3 chunks (size=800 overlap=100)\n"
    );

    let searched = run(kennel_without_chat_model(&state, &server).args([
        "search",
        "moon perigee",
        "--corpus",
        "demo",
    ]));

    assert!(
        searched.status.success(),
        "search exit: {} stderr: {}",
        searched.status,
        stderr(&searched)
    );
    assert_eq!(
        stdout(&searched),
        "0.99  perigee.txt#1  The Moon's perigee is 356,500 km.\n\
         0.80  orbit.txt#1    The Moon orbits Earth.\n"
    );
    assert_eq!(stderr(&searched), "");
}

/// A corpus with a model but no embedded chunk has nothing to score, so the query
/// is never embedded: no request, no key needed, no output, exit 0. The empty
/// document is what makes one: it stores the knowledge base and the model with
/// zero chunks.
#[test]
fn a_corpus_with_no_embedded_chunk_makes_no_embedding_request() {
    let state = workspace();
    let add_stub = stub(None);
    let directory = workspace();
    let path = directory.path().join("empty.txt");
    std::fs::write(&path, "").expect("the empty fixture is written");
    let path = path.to_string_lossy().into_owned();

    let added = run(kennel(&state, &add_stub).args(["corpus", "add", &path, "--name", "empty"]));
    assert!(added.status.success(), "exit: {}", added.status);
    assert_eq!(
        stdout(&added),
        "empty: 1 documents, 0 chunks (size=800 overlap=100)\n"
    );

    let mut server = mockito::Server::new();
    let mock = server.mock("POST", "/embeddings").expect(0).create();

    // No key and no model, but the stub's URL is set: a request would be visible.
    let searched = run(kennel_without_provider(&state)
        .env("KENNEL_BASE_URL", server.url())
        .args(["search", "moon", "--corpus", "empty"]));

    mock.assert();
    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(stdout(&searched), "");
    assert_eq!(stderr(&searched), "");
}

/// A chunk whose stored vector is shorter than the query's is skipped, not scored
/// and not an error: one stale row must not fail the query or panic on the length
/// difference.
#[test]
fn a_chunk_with_a_shorter_stored_vector_is_skipped() {
    let state = workspace();
    let server = stub(None);
    ingest(&state, &server);

    // `orbit.txt#1` scores 0.80 against the query. Replace its 3-dimension vector
    // with a 2-dimension blob, which is the shape a partially migrated corpus has.
    let connection = connect(&state);
    let updated = connection
        .execute(
            "UPDATE chunks SET embedding = ?1
              WHERE id = (SELECT c.id FROM chunks c
                            JOIN documents d ON c.document_id = d.id
                           WHERE d.path = 'orbit.txt')",
            rusqlite::params![vec![0_u8; 8]],
        )
        .expect("the shorter blob is stored");
    assert_eq!(updated, 1, "the fixture chunk was not updated");
    drop(connection);

    let searched =
        run(kennel(&state, &server).args(["search", "moon perigee", "--corpus", "demo"]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "0.99  perigee.txt#1  The Moon's perigee is 356,500 km.\n"
    );
    assert_eq!(stderr(&searched), "");
}

/// A usage error exits 2 with the usage line and touches neither the state file
/// nor the provider.
#[test]
fn usage_errors_exit_2_with_the_usage_line() {
    let state = workspace();
    let server = stub(None);

    let cases: [&[&str]; 11] = [
        &["search", "--corpus", "demo"],
        &["search", "moon"],
        &["search", "moon", "--corpus", "demo", "--k", "0"],
        &["search", "moon", "--corpus", "demo", "--k", "many"],
        &["search", "moon", "--corpus", "demo", "--min-score", "1.5"],
        &["search", "moon", "--corpus", "demo", "--min-score", "high"],
        &["search", "moon", "--corpus", "demo", "--bogus"],
        &["search", "moon", "--corpus", "", "--mode", "keyword"],
        &["search", "moon", "--corpus", "demo", "--mode", "vector"],
        &["search", "moon", "--corpus", "demo", "--mode", ""],
        &["search", "moon", "--corpus", "demo", "--mode"],
    ];

    for args in cases {
        let output = run(kennel(&state, &server).args(args));

        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?} exit: {}",
            output.status
        );
        assert!(output.stdout.is_empty(), "{args:?} stdout is not empty");

        let stderr = stderr(&output);
        assert_eq!(stderr.lines().count(), 1, "{args:?} stderr: {stderr:?}");
        assert!(
            stderr.starts_with("Usage: kennel"),
            "{args:?} stderr: {stderr:?}"
        );
    }

    assert!(!state_file(&state).exists(), "a usage error wrote state");
}

/// The query is embedded with the model the corpus was stored with, not with the
/// configured default, so a corpus ingested before the default changed still
/// answers. The request assertion is the whole test: the stub only matches a body
/// naming `custom-model` and the stored query.
#[test]
fn search_uses_the_model_stored_on_the_knowledge_base() {
    let state = workspace();
    let directory = corpus();
    let path = directory.path().to_string_lossy().into_owned();
    let add_server = stub(None);

    let added = run(kennel(&state, &add_server).args([
        "corpus",
        "add",
        &path,
        "--name",
        "demo",
        "--embedding-model",
        "custom-model",
    ]));
    assert!(added.status.success(), "exit: {}", added.status);

    let mut server = mockito::Server::new();
    let mock = server
        .mock("POST", "/embeddings")
        .match_body(Matcher::Json(json!({
            "model": "custom-model",
            "input": ["moon perigee"],
        })))
        .with_status(200)
        .with_body(r#"{"data":[{"index":0,"embedding":[1.0,0.0,0.0]}]}"#)
        .expect(1)
        .create();

    let searched =
        run(kennel(&state, &server).args(["search", "moon perigee", "--corpus", "demo"]));

    mock.assert();
    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(
        stdout(&searched),
        "0.99  perigee.txt#1  The Moon's perigee is 356,500 km.\n\
         0.80  orbit.txt#1    The Moon orbits Earth.\n"
    );
}

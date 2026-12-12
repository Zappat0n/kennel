//! End-to-end checks of `kennel corpus`: ingest, list, remove, and the state
//! file they share.
//!
//! Every child runs from the repository root, so a fixture path in an argument
//! is the same path the proof uses, and receives its own `KENNEL_STATE_DIR`
//! under a temp directory, so no test can see another's corpus. The assertions
//! about rows open that file with `rusqlite` directly: the schema is the
//! product's contract, not something to take on trust from the code that wrote
//! it.
//!
//! `corpus add` embeds every chunk (T-v04-02), so every child is pointed at one
//! process-wide stub `/embeddings` endpoint that answers a constant vector per
//! input. The ingest counts, the re-ingest behaviour and the errors this file
//! asserts are unchanged by that: the stub makes no assertion about the vectors,
//! and no test needs a real provider, a key or a network.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use rusqlite::Connection;
use tempfile::TempDir;

/// The proof's corpus, relative to the repository root.
const FIXTURE_CORPUS: &str = "tests/fixtures/corpus";
const FIXTURE_PDF: &str = "tests/fixtures/pdf";
const PROOF_LINE: &str = "demo: 3 documents, 41 chunks (size=800 overlap=100)\n";

/// The v0.4-01 schema, before T-v04-02 added the embedding columns.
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

/// One stub for the whole test binary, holding its server alive.
struct EmbeddingStub {
    server: mockito::ServerGuard,
    _mock: mockito::Mock,
}

static STUB: OnceLock<EmbeddingStub> = OnceLock::new();

/// The constant vector every chunk and query gets. Ingest never asserts a score,
/// so one value is enough: what matters is that the `data` list has exactly one
/// entry per input, because the client treats anything else as a shape error.
fn embedding_stub() -> &'static EmbeddingStub {
    STUB.get_or_init(|| {
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/embeddings")
            .with_body_from_request(|request| {
                let body = request
                    .body()
                    .expect("the stub reads the request body")
                    .clone();
                let parsed: serde_json::Value =
                    serde_json::from_slice(&body).expect("the request body is JSON");
                let inputs = parsed
                    .get("input")
                    .and_then(|input| input.as_array())
                    .expect("the request carries an input list");

                let data: Vec<serde_json::Value> = (0..inputs.len())
                    .map(|index| serde_json::json!({"index": index, "embedding": [0.1, 0.2, 0.3, 0.4]}))
                    .collect();

                serde_json::to_vec(&serde_json::json!({ "data": data }))
                    .expect("the stub body serializes")
            })
            .create();

        EmbeddingStub {
            server,
            _mock: mock,
        }
    })
}

fn workspace() -> TempDir {
    tempfile::tempdir().expect("failed to create a temp directory")
}

/// The provider environment every child needs now that ingest embeds. The value
/// of the key is a placeholder: the stub ignores it.
fn provider_env(command: &mut Command) {
    command
        .env("KENNEL_BASE_URL", embedding_stub().server.url())
        .env("KENNEL_API_KEY", "test")
        .env("KENNEL_MODEL", "test-model")
        .env_remove("KENNEL_EMBEDDING_MODEL");
}

/// The binary, run from the repository root with an isolated state directory.
/// The subdirectory is deliberately one level down, so every command proves the
/// state directory is created on demand.
fn kennel(state: &TempDir) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("KENNEL_STATE_DIR", state.path().join("state"));
    provider_env(&mut command);
    command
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

fn add(state: &TempDir, path: &str, name: &str) -> Output {
    run(kennel(state).args(["corpus", "add", path, "--name", name]))
}

fn list(state: &TempDir) -> Output {
    run(kennel(state).args(["corpus", "list"]))
}

fn remove(state: &TempDir, name: &str) -> Output {
    run(kennel(state).args(["corpus", "remove", name]))
}

fn state_file(state: &TempDir) -> PathBuf {
    state.path().join("state").join("state.sqlite3")
}

fn connect(state: &TempDir) -> Connection {
    Connection::open(state_file(state)).expect("the state file opens")
}

fn created_at(connection: &Connection, name: &str) -> String {
    connection
        .query_row(
            "SELECT created_at FROM knowledge_bases WHERE name = ?1",
            rusqlite::params![name],
            |row| row.get(0),
        )
        .expect("the knowledge base row exists")
}

fn count(connection: &Connection, table: &str) -> i64 {
    connection
        .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
            row.get(0)
        })
        .expect("the count query runs")
}

fn chunk_ids(connection: &Connection) -> Vec<i64> {
    let mut statement = connection
        .prepare("SELECT id FROM chunks ORDER BY id")
        .expect("the chunk query prepares");
    let rows = statement
        .query_map([], |row| row.get(0))
        .expect("the chunk query runs");

    rows.collect::<Result<Vec<i64>, _>>()
        .expect("the chunk ids read")
}

fn document_paths(connection: &Connection) -> Vec<String> {
    let mut statement = connection
        .prepare("SELECT path FROM documents ORDER BY path")
        .expect("the document query prepares");
    let rows = statement
        .query_map([], |row| row.get::<_, String>(0))
        .expect("the document query runs");

    rows.collect::<Result<Vec<String>, _>>()
        .expect("the document paths read")
}

fn chunk_text(connection: &Connection, path: &str, ordinal: i64) -> String {
    connection
        .query_row(
            "SELECT c.text FROM chunks c
               JOIN documents d ON c.document_id = d.id
              WHERE d.path = ?1 AND c.ordinal = ?2",
            rusqlite::params![path, ordinal],
            |row| row.get(0),
        )
        .expect("the chunk exists")
}

fn has_column(connection: &Connection, table: &str, column: &str) -> bool {
    let mut statement = connection
        .prepare(&format!("PRAGMA table_info({table})"))
        .expect("the pragma prepares");
    let rows = statement
        .query_map([], |row| row.get::<_, String>(1))
        .expect("the pragma runs");

    rows.collect::<Result<Vec<String>, _>>()
        .expect("the column names read")
        .iter()
        .any(|name| name == column)
}

#[test]
fn add_prints_the_proof_line_and_list_prints_the_aligned_line() {
    let state = workspace();

    let added = add(&state, FIXTURE_CORPUS, "demo");

    assert!(added.status.success(), "exit: {}", added.status);
    assert_eq!(stdout(&added), PROOF_LINE);
    assert_eq!(stderr(&added), "");

    let listed = list(&state);

    assert!(listed.status.success(), "exit: {}", listed.status);
    assert_eq!(
        stdout(&listed),
        "demo  tests/fixtures/corpus  3 documents  41 chunks\n"
    );
    assert_eq!(stderr(&listed), "");
}

#[test]
fn custom_chunk_flags_set_the_window_and_the_chunk_count() {
    let state = workspace();

    let added = run(kennel(&state).args([
        "corpus",
        "add",
        "tests/fixtures/corpus/moon.md",
        "--name",
        "small",
        "--size",
        "100",
        "--overlap",
        "20",
    ]));

    assert!(added.status.success(), "exit: {}", added.status);
    // moon.md is 1229 characters: windows at 0, 80, … up to the final tail,
    // so the 80-character step gives 16 chunks.
    assert_eq!(
        stdout(&added),
        "small: 1 documents, 16 chunks (size=100 overlap=20)\n"
    );
    assert_eq!(stderr(&added), "");

    let connection = connect(&state);
    assert_eq!(document_paths(&connection), vec!["moon.md".to_owned()]);
    assert_eq!(count(&connection, "chunks"), 16);
}

#[test]
fn list_of_an_untouched_state_prints_nothing_and_creates_no_file() {
    let state = workspace();

    let listed = list(&state);

    assert!(listed.status.success(), "exit: {}", listed.status);
    assert!(stdout(&listed).is_empty(), "stdout: {:?}", stdout(&listed));
    assert_eq!(stderr(&listed), "");
    assert!(
        !state_file(&state).exists(),
        "list created a state file it did not need"
    );
}

/// `remove` shares `list`'s policy: a name that cannot exist is an error, and
/// the state file is not created just to report it.
#[test]
fn remove_of_a_missing_knowledge_base_creates_no_state_file() {
    let state = workspace();

    let removed = remove(&state, "ghost");

    assert_eq!(removed.status.code(), Some(1), "exit: {}", removed.status);
    assert!(
        stdout(&removed).is_empty(),
        "stdout: {:?}",
        stdout(&removed)
    );
    assert_eq!(
        stderr(&removed),
        "error: knowledge base 'ghost' does not exist\n"
    );
    assert!(
        !state_file(&state).exists(),
        "remove created a state file it did not need"
    );
}

/// Re-adding a knowledge base points it at the new root and does not prune: a
/// document the directory does not contain is added alongside its documents,
/// survives a re-scan of the directory, and the creation time stays the row's,
/// not the run's.
#[test]
fn re_adding_a_knowledge_base_points_it_at_the_new_root_without_pruning() {
    let state = workspace();

    assert!(add(&state, FIXTURE_CORPUS, "demo").status.success());
    let first_created_at = created_at(&connect(&state), "demo");

    // `text.pdf` is not in the directory, so it is a fourth document rather
    // than a replacement of one; the directory's three keep their chunks.
    assert!(
        add(&state, "tests/fixtures/pdf/text.pdf", "demo")
            .status
            .success()
    );

    assert_eq!(
        stdout(&list(&state)),
        "demo  tests/fixtures/pdf/text.pdf  4 documents  42 chunks\n"
    );

    let connection = connect(&state);
    assert_eq!(count(&connection, "documents"), 4);
    assert_eq!(count(&connection, "chunks"), 42);
    drop(connection);

    // A whole second has to pass for an unchanged timestamp to mean anything.
    std::thread::sleep(std::time::Duration::from_secs(1));
    assert!(add(&state, FIXTURE_CORPUS, "demo").status.success());

    assert_eq!(
        stdout(&list(&state)),
        "demo  tests/fixtures/corpus  4 documents  42 chunks\n"
    );

    let connection = connect(&state);
    assert_eq!(count(&connection, "documents"), 4);
    assert_eq!(count(&connection, "chunks"), 42);
    assert_eq!(created_at(&connection, "demo"), first_created_at);
}

/// The two sentences later proofs cite must be in the chunks they cite
/// (`moon.md#1` and `moon.md#2`), not merely somewhere in the file.
#[test]
fn the_fixture_corpus_lands_the_cited_sentences_in_their_chunks() {
    let state = workspace();
    let added = add(&state, FIXTURE_CORPUS, "demo");
    assert!(added.status.success(), "exit: {}", added.status);

    let connection = connect(&state);

    assert_eq!(
        document_paths(&connection),
        vec![
            "moon.md".to_owned(),
            "planets.csv".to_owned(),
            "stars.json".to_owned()
        ]
    );

    let first = chunk_text(&connection, "moon.md", 1);
    let second = chunk_text(&connection, "moon.md", 2);

    assert!(
        first.contains("The Moon orbits Earth at an average distance of"),
        "chunk 1: {first:?}"
    );
    assert!(
        second.contains("The Moon's perigee (closest approach) is 356,500 km"),
        "chunk 2: {second:?}"
    );
    assert_eq!(count(&connection, "documents"), 3);
    assert_eq!(count(&connection, "chunks"), 41);
}

#[test]
fn re_adding_replaces_the_chunks_with_new_ids_and_the_same_counts() {
    let state = workspace();

    let first = add(&state, FIXTURE_CORPUS, "demo");
    assert!(first.status.success(), "exit: {}", first.status);

    let before = chunk_ids(&connect(&state));
    assert_eq!(before.len(), 41);

    let second = add(&state, FIXTURE_CORPUS, "demo");
    assert!(second.status.success(), "exit: {}", second.status);
    assert_eq!(stdout(&second), PROOF_LINE);

    let connection = connect(&state);
    let after = chunk_ids(&connection);

    assert_eq!(after.len(), 41, "re-ingest grew the chunk table");
    assert_eq!(count(&connection, "documents"), 3);
    assert!(
        before.iter().all(|id| !after.contains(id)),
        "re-ingest reused chunk ids: {before:?} then {after:?}"
    );

    // Each document's ordinals are still the contiguous 1..n the citations
    // assume.
    for (path, chunks) in [("moon.md", 2), ("planets.csv", 20), ("stars.json", 19)] {
        let last = chunk_text(&connection, path, chunks);
        assert!(!last.is_empty(), "{path} lost its last chunk");
    }
}

#[test]
fn remove_cascades_and_leaves_an_empty_list() {
    let state = workspace();
    assert!(add(&state, FIXTURE_CORPUS, "demo").status.success());

    let removed = remove(&state, "demo");

    assert!(removed.status.success(), "exit: {}", removed.status);
    assert_eq!(stdout(&removed), "removed demo (3 documents, 41 chunks)\n");

    let connection = connect(&state);
    assert_eq!(count(&connection, "knowledge_bases"), 0);
    assert_eq!(count(&connection, "documents"), 0);
    assert_eq!(count(&connection, "chunks"), 0);

    let listed = list(&state);
    assert_eq!(stdout(&listed), "");
    assert!(listed.status.success(), "exit: {}", listed.status);

    let again = remove(&state, "demo");
    assert_eq!(again.status.code(), Some(1), "exit: {}", again.status);
    assert!(stdout(&again).is_empty());

    let stderr = stderr(&again);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(stderr.contains("demo"), "stderr: {stderr:?}");
    assert!(stderr.contains("does not exist"), "stderr: {stderr:?}");
}

#[test]
fn every_supported_text_format_is_one_document() {
    let state = workspace();
    let source = workspace();

    for (name, file) in [
        ("txt", "note.txt"),
        ("md", "note.md"),
        ("markdown", "note.markdown"),
        ("csv", "table.csv"),
        ("json", "data.json"),
    ] {
        std::fs::write(source.path().join(file), "one small document")
            .expect("the fixture file is written");

        let path = source.path().join(file).to_string_lossy().into_owned();
        let added = add(&state, &path, name);

        assert!(added.status.success(), "{file} exit: {}", added.status);
        assert_eq!(
            stdout(&added),
            format!("{name}: 1 documents, 1 chunks (size=800 overlap=100)\n"),
            "{file}"
        );
    }

    let connection = connect(&state);
    assert_eq!(count(&connection, "documents"), 5);

    let mut statement = connection
        .prepare("SELECT path FROM documents ORDER BY path")
        .expect("the document query prepares");
    let paths = statement
        .query_map([], |row| row.get::<_, String>(0))
        .expect("the document query runs")
        .collect::<Result<Vec<String>, _>>()
        .expect("the paths read");

    assert_eq!(
        paths,
        vec![
            "data.json".to_owned(),
            "note.markdown".to_owned(),
            "note.md".to_owned(),
            "note.txt".to_owned(),
            "table.csv".to_owned(),
        ]
    );
}

#[test]
fn an_empty_text_file_is_one_document_with_no_chunks() {
    let state = workspace();
    let source = workspace();
    let path = source.path().join("empty.txt");
    std::fs::write(&path, "").expect("the empty fixture is written");
    let path = path.to_string_lossy().into_owned();

    let added = add(&state, &path, "empty");

    assert!(added.status.success(), "exit: {}", added.status);
    assert_eq!(
        stdout(&added),
        "empty: 1 documents, 0 chunks (size=800 overlap=100)\n"
    );

    let connection = connect(&state);
    assert_eq!(document_paths(&connection), vec!["empty.txt".to_owned()]);
    assert_eq!(count(&connection, "chunks"), 0);
}

#[cfg(unix)]
#[test]
fn a_directory_walk_is_recursive_reads_file_links_and_skips_directories() {
    let state = workspace();
    let source = workspace();
    let root = source.path().join("corpus");

    std::fs::create_dir_all(root.join("nested")).expect("the nested directory is created");
    std::fs::write(root.join("notes.md"), "notes").expect("the markdown file is written");
    std::fs::write(root.join("nested").join("plan.txt"), "plan")
        .expect("the nested text file is written");
    std::fs::write(root.join("image.png"), "not text").expect("the image is written");

    // A link back to the root: a walk that followed it would not terminate.
    std::os::unix::fs::symlink(&root, root.join("loop")).expect("the symlink is created");
    // A link to a file is read like the file itself.
    std::os::unix::fs::symlink(root.join("notes.md"), root.join("link.txt"))
        .expect("the file symlink is created");

    let path = root.to_string_lossy().into_owned();
    let added = add(&state, &path, "walk");

    assert!(added.status.success(), "exit: {}", added.status);
    assert_eq!(
        stdout(&added),
        "walk: 3 documents, 3 chunks (size=800 overlap=100)\n"
    );

    let connection = connect(&state);
    assert_eq!(
        document_paths(&connection),
        vec![
            "link.txt".to_owned(),
            "nested/plan.txt".to_owned(),
            "notes.md".to_owned()
        ]
    );
}

#[test]
fn an_unsupported_single_file_is_a_named_error() {
    let state = workspace();
    let source = workspace();
    let path = source.path().join("notes.bin");
    std::fs::write(&path, "binary").expect("the unsupported fixture is written");
    let path = path.to_string_lossy().into_owned();

    let added = add(&state, &path, "demo");

    assert_eq!(added.status.code(), Some(1), "exit: {}", added.status);
    assert!(stdout(&added).is_empty(), "stdout: {:?}", stdout(&added));

    let stderr = stderr(&added);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(
        stderr.starts_with("error: unsupported file type:"),
        "stderr: {stderr:?}"
    );
    assert!(stderr.contains("notes.bin"), "stderr: {stderr:?}");

    // A failed add leaves the corpus empty; the state file itself may exist,
    // because the path is readable and the command opens it before `rag::add`
    // rejects the file's type.
    assert_eq!(stdout(&list(&state)), "");
}

#[test]
fn a_missing_path_is_a_named_error() {
    let state = workspace();

    let added = add(&state, "no-such-corpus", "demo");

    assert_eq!(added.status.code(), Some(1), "exit: {}", added.status);
    assert!(stdout(&added).is_empty(), "stdout: {:?}", stdout(&added));

    let stderr = stderr(&added);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(
        stderr.starts_with("error: cannot read"),
        "stderr: {stderr:?}"
    );
    assert!(stderr.contains("no-such-corpus"), "stderr: {stderr:?}");
    assert!(
        !state_file(&state).exists(),
        "a path that cannot be read created a state file"
    );
}

#[test]
fn usage_errors_exit_2_with_the_usage_line_and_touch_nothing() {
    let state = workspace();

    let cases: [&[&str]; 9] = [
        &["corpus", "add", FIXTURE_CORPUS],
        &["corpus", "add", "--name", "demo"],
        &[
            "corpus",
            "add",
            FIXTURE_CORPUS,
            "--name",
            "demo",
            "--size",
            "0",
        ],
        &[
            "corpus",
            "add",
            FIXTURE_CORPUS,
            "--name",
            "demo",
            "--overlap",
            "800",
        ],
        &[
            "corpus",
            "add",
            FIXTURE_CORPUS,
            "--name",
            "demo",
            "--overlap",
            "900",
        ],
        &["corpus", "add", FIXTURE_CORPUS, "--name"],
        &["corpus", "bogus"],
        &["corpus", "remove", ""],
        &["corpus", "remove", "  "],
    ];

    for args in cases {
        let output = run(kennel(&state).args(args));

        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?} exit: {}",
            output.status
        );
        assert!(
            output.stdout.is_empty(),
            "{args:?} stdout: {:?}",
            stdout(&output)
        );

        let stderr = stderr(&output);
        assert_eq!(stderr.lines().count(), 1, "{args:?} stderr: {stderr:?}");
        assert!(
            stderr.starts_with("Usage: kennel"),
            "{args:?} stderr: {stderr:?}"
        );
    }

    assert!(!state_file(&state).exists(), "a usage error wrote state");
}

#[test]
fn a_pdf_with_a_text_layer_keeps_its_sentence() {
    let state = workspace();
    let path = Path::new(FIXTURE_PDF).join("text.pdf");
    let path = path.to_string_lossy().into_owned();

    let added = add(&state, &path, "pdf");

    assert!(added.status.success(), "exit: {}", added.status);
    assert_eq!(
        stdout(&added),
        "pdf: 1 documents, 1 chunks (size=800 overlap=100)\n"
    );

    let connection = connect(&state);
    assert_eq!(document_paths(&connection), vec!["text.pdf".to_owned()]);
    assert!(
        chunk_text(&connection, "text.pdf", 1).contains("The Moon's perigee is 356,500 km."),
        "the sentence was not extracted"
    );
}

#[test]
fn a_scanned_pdf_is_a_named_error_and_stores_nothing() {
    let state = workspace();
    let path = Path::new(FIXTURE_PDF).join("scanned.pdf");
    let path = path.to_string_lossy().into_owned();

    let added = add(&state, &path, "scan");

    assert_eq!(added.status.code(), Some(1), "exit: {}", added.status);
    assert!(stdout(&added).is_empty(), "stdout: {:?}", stdout(&added));

    let stderr = stderr(&added);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(
        stderr.starts_with("error: no text layer in"),
        "stderr: {stderr:?}"
    );
    assert!(stderr.contains("scanned.pdf"), "stderr: {stderr:?}");

    let listed = list(&state);
    assert_eq!(stdout(&listed), "", "a failed add created a knowledge base");
}

#[test]
fn two_state_directories_do_not_see_each_other() {
    let first = workspace();
    let second = workspace();

    assert!(add(&first, FIXTURE_CORPUS, "demo").status.success());

    assert_eq!(stdout(&list(&second)), "");

    let source = workspace();
    let path = source.path().join("only.txt");
    std::fs::write(&path, "only here").expect("the fixture is written");
    let path = path.to_string_lossy().into_owned();
    assert!(add(&second, &path, "other").status.success());

    assert_eq!(
        stdout(&list(&first)),
        "demo  tests/fixtures/corpus  3 documents  41 chunks\n"
    );

    // Two knowledge bases in one file, padded so every column lines up.
    assert!(
        add(&first, "tests/fixtures/corpus/moon.md", "moons")
            .status
            .success()
    );
    assert_eq!(
        stdout(&list(&first)),
        concat!(
            "demo   tests/fixtures/corpus          3 documents  41 chunks\n",
            "moons  tests/fixtures/corpus/moon.md  1 documents  2 chunks\n",
        )
    );
}

#[test]
fn a_file_that_is_not_utf8_is_a_named_error() {
    let state = workspace();
    let source = workspace();
    let path = source.path().join("bad.txt");
    std::fs::write(&path, [0xff, 0xfe, 0x00]).expect("the fixture is written");
    let path = path.to_string_lossy().into_owned();

    let added = add(&state, &path, "bad");

    assert_eq!(added.status.code(), Some(1), "exit: {}", added.status);
    assert!(stdout(&added).is_empty(), "stdout: {:?}", stdout(&added));

    let stderr = stderr(&added);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(stderr.contains("not valid UTF-8"), "stderr: {stderr:?}");
    assert!(stderr.contains("bad.txt"), "stderr: {stderr:?}");
}

/// The state directory is the one thing a user has to be able to find and fix,
/// so a failure to create it names it and exits 1 rather than panicking.
#[test]
fn an_unusable_state_directory_is_a_named_error() {
    let state = workspace();
    let blocked = state.path().join("blocked");
    std::fs::write(&blocked, "not a directory").expect("the blocker file is written");

    let mut command = Command::new(env!("CARGO_BIN_EXE_kennel"));
    command
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("KENNEL_STATE_DIR", &blocked)
        .args(["corpus", "add", FIXTURE_CORPUS, "--name", "demo"]);
    provider_env(&mut command);

    let output = run(&mut command);

    assert_eq!(output.status.code(), Some(1), "exit: {}", output.status);
    assert!(stdout(&output).is_empty(), "stdout: {:?}", stdout(&output));

    let stderr = stderr(&output);
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(
        stderr.starts_with("error: cannot create "),
        "stderr: {stderr:?}"
    );
    assert!(stderr.contains("blocked"), "stderr: {stderr:?}");
}

/// A state file written by v0.4-01 has no embedding column and no model. Opening
/// it migrates the tables in place — `ALTER TABLE ADD COLUMN`, never a refusal —
/// so the chunks it holds survive, their vectors are `NULL`, and a search over
/// them answers nothing instead of failing (ADR 0006).
#[test]
fn a_v0_4_01_state_file_is_migrated_in_place() {
    let state = workspace();
    std::fs::create_dir_all(state.path().join("state")).expect("the state directory is created");

    let connection = Connection::open(state_file(&state)).expect("the old file opens");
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
    drop(connection);

    let listed = list(&state);

    assert!(listed.status.success(), "exit: {}", listed.status);
    assert_eq!(stdout(&listed), "old  docs  1 documents  1 chunks\n");

    let connection = connect(&state);

    assert!(has_column(&connection, "chunks", "embedding"));
    assert!(has_column(
        &connection,
        "knowledge_bases",
        "embedding_model"
    ));
    assert!(has_column(&connection, "knowledge_bases", "dimensions"));
    assert_eq!(count(&connection, "chunks"), 1);
    assert_eq!(
        chunk_text(&connection, "notes.md", 1),
        "text from before embeddings"
    );

    let embedding: Option<Vec<u8>> = connection
        .query_row("SELECT embedding FROM chunks", [], |row| row.get(0))
        .expect("the added column reads");
    assert_eq!(embedding, None, "an old chunk cannot have a vector");
    drop(connection);

    // No stored model means nothing to embed a query with, so the answer is no
    // hits: a successful, empty search rather than an error or a network call.
    let searched = run(kennel(&state).args(["search", "anything", "--corpus", "old"]));

    assert!(searched.status.success(), "exit: {}", searched.status);
    assert_eq!(stdout(&searched), "");
    assert_eq!(stderr(&searched), "");
}

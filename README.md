# Kennel

Self-hosted Rust framework for building an AI agent, and — from v0.8 — an operations platform for running it. One binary, one SQLite file, designed for a 2 GB VPS with remote LLM APIs.

**Status: v0.1–v0.3 implemented on disk; v0.4 in progress; CI has not run since T-v01-02.** Each task's `Do`, `Proof` and `Mock` — including the exact output every command prints — live in [`docs/tasks.md`](docs/tasks.md). The rebuild is incremental and vertical: each version ends in a command whose real output is the proof. `kennel search` ranks a corpus by cosine and falls back to keyword term coverage, selectable with `--mode auto|keyword`; T-v04-03 is that fallback, and the SQLite FTS5 form replaces its in-memory index at v0.8. `kennel ask "<prompt>" --corpus <name>` attaches that corpus to the run as a run-scoped `search_knowledge(query, k)` tool — it is not in `kennel tools list`, because a run without `--corpus` cannot call it — and instructs the agent to cite exactly the `document#ordinal` citations the tool returns; a name the state file does not hold is one `error:` line and exit 1 before the first chat request, and `--corpus` together with `--replay` is a usage error.

- `docs/prd.md` — problem, users, principles, domain model, functional and non-functional requirements, the release order, resolved decisions
- `docs/tasks.md` — the plan: one task per PR, each with `Reqs`, `Do`, `Proof`, `Mock` and `Done`; version gates
- `docs/architecture.md` — target design: one binary until v0.8, run lifecycle, event schema, streaming, module boundaries
- `docs/adr/` — accepted decisions: `0001-stack.md`, `0002-crate-boundaries.md`, `0003-sqlite-only.md`, `0004-mcp-client.md`, `0005-pdf-extraction.md`, `0006-embeddings.md`

Corpus state — and from v0.5 session and memory state — lives in one SQLite file: `$KENNEL_STATE_DIR/state.sqlite3`, else `$XDG_DATA_HOME/kennel/state.sqlite3`, else `$HOME/.local/share/kennel/state.sqlite3`. `KENNEL_STATE_DIR` names the directory, not the file; the directory is created on demand, and every open sets WAL, `synchronous=NORMAL`, a busy timeout and `foreign_keys=ON` (ADR 0003). There is no `kennel state dir` command yet — it arrives with T-v05-03.

Release order: v0.1 one API call → v0.2 tools → v0.3 the ReAct agent → v0.4 knowledge → v0.5 memory → v0.6 planning and reflection → v0.7 code execution → v0.8 multi-agent *and the platform begins* → v0.9 evaluation → v1.0 operable. Each version is runnable on its own and depends only on the versions before it.

The repository is one crate from v0.1: `Cargo.toml` and `src/` appeared with T-v01-01, modules appear with the version that introduces them. `src/lib.rs` exposes those modules to the integration tests and `src/main.rs` wires the CLI. There is no Cargo workspace, no second crate and no UI until the platform lands at v0.8.

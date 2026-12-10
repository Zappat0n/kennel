# Kennel

Self-hosted Rust framework for building an AI agent, and — from v0.8 — an operations platform for running it. One binary, one SQLite file, designed for a 2 GB VPS with remote LLM APIs.

**Status: v0.1 implemented on disk; v0.2 in progress. T-v01-01 (binary skeleton and CI), T-v01-02 (config and secret loading), T-v01-03 (one provider call with a recorded mock), T-v01-04 (`kennel ask`), T-v01-05 (`kennel ask --trace`), T-v02-01 (tool definition, schema and the calculator), T-v02-02 (registry, allowlist and dispatch) and T-v02-03 (tool-call round trip in `kennel ask`) are implemented on disk. CI has not run for T-v01-02 through T-v02-03. `kennel provider check` makes one real chat call; `kennel ask` sends the tool definitions with its request, runs each requested tool through the registry, prints `[tool] <name> <args> -> <result>` on stderr and calls the provider again up to eight times, summing usage into the final `tokens:` line; `--trace` writes its numbered lines to stderr, so stdout stays answer-only; `kennel tool schema calculator` prints the schema derived from the argument type, `kennel tool run calculator --args '<json>'` runs it without a provider call, and `kennel tools list` prints one line per callable tool.** The previous tree was deleted on 2026-12-10 because it shipped types and abstractions before anything could run. The rebuild is incremental and vertical: each version ends in a command whose real output is the proof.

- `docs/prd.md` — problem, users, principles, domain model, functional and non-functional requirements, the release order, resolved decisions
- `docs/tasks.md` — the plan: one task per PR, each with `Reqs`, `Do`, `Proof`, `Mock` and `Done`; version gates
- `docs/architecture.md` — target design: one binary until v0.8, run lifecycle, event schema, streaming, module boundaries
- `docs/adr/` — accepted decisions: `0001-stack.md`, `0002-crate-boundaries.md`, `0003-sqlite-only.md`

Release order: v0.1 one API call → v0.2 tools → v0.3 the ReAct agent → v0.4 knowledge → v0.5 memory → v0.6 planning and reflection → v0.7 code execution → v0.8 multi-agent *and the platform begins* → v0.9 evaluation → v1.0 operable. Each version is runnable on its own and depends only on the versions before it.

The repository is one crate from v0.1: `Cargo.toml` and `src/` appeared with T-v01-01, modules appear with the version that introduces them. `src/lib.rs` exposes those modules to the integration tests and `src/main.rs` wires the CLI. There is no Cargo workspace, no second crate and no UI until the platform lands at v0.8.

# ADR 0001 — Stack

- **Status:** Accepted
- **Date:** 2026-12-09
- **Applies:** the Rust toolchain and the CLI from v0.1; the web shell, ORM and store from v0.8.

## Context

Kennel must run on a 2 GB VPS with 1–2 vCPU, ship as a single binary, and be operated by one person with SSH and a browser. The PRD rules out a Python or Node runtime (PRD §1.1, §1.4) and rules out local model inference, so the LLM work is HTTP to an OpenAI-compatible endpoint.

No code exists. This decision is the stack the rebuild will use, not a description of a tree. The agent half is needed at v0.1; the platform half is not needed until v0.8, when a tree of runs and approvals cannot be operated from a terminal.

The platform side is not the interesting part of the product but it is unavoidable once it arrives: authentication, schema migrations, a background worker with a queue, scheduled tasks, a session cookie, and server-rendered pages. Every hour spent rebuilding those is an hour not spent on the agent loop.

## Decision

- **Language:** Rust (edition 2021, toolchain pinned in `rust-toolchain.toml` at T-v01-01).
- **Agent runtime:** tokio, reqwest, serde, schemars (JSON Schema for tool definitions), tracing. In one binary crate until v0.8 (ADR 0002).
- **Web / app shell (v0.8):** Loco 1.4 on axum 0.8 — Loco's `Hooks` trait for boot, routes and initializers.
- **ORM / migrations (v0.8):** SeaORM 2.0 through Loco, with migrations in a dedicated `migration` crate at `platform/migration/`. Created when the platform is created, not before.
- **Views (v0.8):** Tera, server-rendered, Turbo Streams delivered over SSE. No JS build step; no SPA.
- **Store (v0.8):** SQLite only — see [ADR 0003](0003-sqlite-only.md). Not re-argued here.
- **Sandbox:** wasmtime; a hosted sandbox is a remote service and does not fit the single-binary, no-extra-service constraint.

## Consequences

Positive:

- The agent is a plain binary for seven versions, so provider calls, tools, the loop, retrieval, memory, planning and the sandbox are testable with `cargo test` and no server.
- When the platform does arrive, Loco supplies auth, users, mailer, migrations, task runner, queue, scheduler, cache and a request test harness; the first platform task is domain work, not plumbing.
- Rust's type system carries the tool/provider traits and the event payload types, which is the part of the design that benefits most from static checking.
- Turbo over SSE keeps the browser side to HTML fragments, so the deployable stays one binary and the memory budget stays under the §6.1 ceiling.
- SeaORM's query builder and `EXPLAIN QUERY PLAN`-testable helpers fit indexes that must be verified (T-v08-04).

Negative:

- The stack is split in time: the agent half is proven by v0.7, the platform half is unproven until v0.8. That is deliberate — it is the same split between "an agent" and "operating an agent", and the second half only becomes necessary when a tree of runs can no longer be operated from a terminal.
- Loco and SeaORM 2.0 are both young; upgrades can break the platform. Mitigation: the framework is confined to `platform/` (ADR 0002), versions are pinned, and each release sign-off includes an upgrade check (PRD §10).
- Loco's generator and convention layer is a learning cost, and its documentation lags the code; the version-matched reference is Loco's own docs for the pinned release.
- Tera + Turbo over SSE means no client-side state machine: every interaction is a request. That is a feature at this scale and a ceiling later, accepted deliberately.
- Compile times for a binary that links SeaORM and Loco (from v0.8) are minutes, not seconds.

## Rejected alternatives

- **Bare axum.** Rejected: it rebuilds auth, sessions, CSRF, migrations, task runner, queue, scheduler and mailer by hand — months of work that is not the product, and each piece is a place to get security wrong.
- **actix-web.** Rejected: no Loco, so it inherits the bare-axum problem and adds a second ecosystem to learn. Its performance edge is irrelevant at one operator and two concurrent runs.
- **Python or Node runtime.** Rejected: PRD §1.1 rules the runtime out, and the per-process RSS of an interpreter plus framework would consume a large share of the 2 GB budget before any agent runs. Also no single-binary deployment.
- **A hosted sandbox service instead of wasmtime.** Rejected: it adds a network dependency, an account and a per-call cost to a product whose constraint is one binary on one VPS. The isolation requirement — an isolated environment with an explicit lifecycle and limits — is kept; the substrate is wasmtime.

# PRD — Kennel

Self-hosted framework and operations platform for AI agents, written in Rust, targeting a 2 GB VPS.

- **Status:** approved (2026-12-09); the delivery order and the platform timing were revised on 2026-12-10. No resolved decision changed.
- **Owner:** single operator
- **Related:** `docs/tasks.md` (work breakdown, IDs `T-v01-01`…`T-v10-04`), `docs/architecture.md` (target design: module layout, run lifecycle, event schema, streaming), `docs/adr/` (accepted decisions)

---

## 1. Overview

### 1.1 Problem

Building an agent is easy; operating one is not. The loop itself is small — a provider call, a tool round trip, a step counter — and every later capability (memory, retrieval, planning, sandboxed execution, multi-agent orchestration, evaluation) lands as an extension of that same loop rather than a rewrite. What that work does not cover is running the agent as a service: who owns the prompt, which version ran, what it cost, which tool call is waiting for a human, and whether last week's change made it worse.

Existing agent platforms assume a cloud budget, a Postgres/Redis cluster, or a Python runtime. On a 2 GB VPS none of those fit.

### 1.2 Product

Kennel is a Rust framework for building an AI agent, and — from v0.8 — an operations platform for running it.

1. **A framework, first and alone until v0.8.** Config, provider client, tools, execution context and event log, the ReAct loop, retrieval, memory, planning, sandbox, orchestration and evaluation — typed Rust in one binary.
2. **A platform, from v0.8.** Versioned agent definitions, run history with full event traces, live trace streaming, human approvals, budgets, schedules, knowledge bases, datasets and eval scorecards through a server-rendered UI.

The order is fixed by dependency: v0.1 is a CLI agent that answers one prompt, each version through v0.7 adds one capability to the same binary, and v0.8 adds multi-agent orchestration and starts the platform in the same release. §8 is the authority on order.

### 1.3 Goals

- Ship a runnable agent at every step: each version from v0.1 to v0.7 ends in a command whose real output can be pasted as evidence, and no agent capability depends on the platform to be useful.
- Run a defined agent end to end and print its ordered trace from the terminal (v0.3), then persist every event and show the same trace in the UI (v0.8).
- Change an agent without redeploying: edit in the UI, save a new version, run it (v0.8).
- Never exceed a configured per-run or per-agent budget without stopping (v0.8).
- Pause a run on a sensitive tool call, approve or deny it, resume it (prompted in the terminal at v0.4, durable inbox at v0.8).
- Operate within 2 GB RAM with no Redis, no Postgres, no external queue, and no local model inference.
- Cover every capability in scope as a composable extension of the same core loop.

### 1.4 Non-goals

- Local LLM inference on the VPS (remote OpenAI-compatible APIs only).
- Multi-tenant accounts, orgs, roles, billing.
- Public API for starting runs (v1 triggers: UI manual + schedule only).
- Webhooks, inbound event triggers.
- React/SPA frontend, mobile app, agent marketplace.
- Postgres/Redis deployments (SQLite is the only store; Postgres support is a possible later port).

---

## 2. Users and use cases

**Primary user:** the operator. One person, SSH access, runs the binary, owns the API key, watches cost.

| Use case | Outcome |
|---|---|
| Define an agent | Name, instructions, model, tools, step and budget limits saved as version 1 |
| Iterate on a prompt | Edit → save as version 2 → run both → compare traces and cost |
| Investigate a failure | Open a run, read the ordered event timeline, see the failing tool and the model's next decision |
| Supervise a risky action | Run pauses; inbox shows the tool call and arguments; approve/deny; run resumes |
| Watch a run live | Trace updates as steps complete, no refresh |
| Schedule recurring work | Cron entry per agent, next run visible, last result visible |
| Check spend | Dashboard shows tokens and USD per agent, per run, per day |
| Improve quality | Turn failed runs into dataset cases, score new versions against them |
| Extend capability | Attach an MCP server, a knowledge base, a WASM tool, or a sub-agent |

---

## 3. Product principles

1. **The loop is the product.** Every capability is an extension of the agent loop's `step`; no capability gets its own execution engine.
2. **Events are the source of truth.** A run is replayable from its event log. Pause/resume, traces, evals, and the UI all read the same stream. No hidden mutable state.
3. **Context is curated, not dumped.** `ExecutionContext` stores everything; the provider request is built per call and may omit, compact, or summarize. Context assembly is a first-class, testable function.
4. **Failures are data.** Tool errors return to the model as observations; they never abort the run. A run fails only when the loop cannot continue.
5. **One binary, one file.** No extra service is required to boot — the CLI from v0.1, the platform from v0.8.
6. **Versioned definitions.** Runs pin an immutable agent version. Editing never changes history.

---

## 4. Domain model

IDs are UUIDv7 (time-ordered). All tables have `created_at`; mutable rows have `updated_at`.

These are the platform tables. They do not exist before v0.8. Until then the CLI keeps corpus, session and memory state in a local SQLite file — CLI state, not this store.

| Entity | Key fields | Notes |
|---|---|---|
| `users` | email, password hash | Loco auth; single operator in practice |
| `api_tokens` | user_id, name, token_hash, last_used_at | Hashed at rest, shown once |
| `providers` | name, base_url, api_key_enc, default_model | OpenAI-compatible endpoints |
| `agents` | name, slug, description, current_version_id, archived_at | Stable identity |
| `agent_versions` | agent_id, version, instructions, model, params (json), config (json), max_steps, budget (json) | Immutable once created |
| `tools` | name, kind (`builtin`\|`mcp`\|`wasm`\|`skill`), config (json), enabled | Global registry |
| `mcp_servers` | name, transport (`stdio`\|`http`), command/url, env_enc, status | Tools discovered at connect time |
| `runs` | agent_id, agent_version_id, session_id, parent_run_id, status, trigger, input, output, error, tokens_in/out, cost_usd, started_at, finished_at, heartbeat_at | |
| `events` | run_id, seq, author, kind, payload (json), created_at | Append-only, unique `(run_id, seq)` |
| `approvals` | run_id, event_id, tool_call_id, tool_name, args (json), status, decided_by, note, decided_at | One per gated call |
| `sessions` | agent_id, title, last_active_at | Groups runs into a conversation |
| `memories` | agent_id, session_id, text, embedding (blob), source_run_id | Long-term, retrieved by similarity |
| `knowledge_bases` | name, provider_id (nullable), embedding_model, dimensions, chunk_size, chunk_overlap | Inherits the default provider unless overridden (PRD §11, decision 1) |
| `documents` | knowledge_base_id, filename, mime, size, status | Ingest pipeline |
| `chunks` | document_id, ordinal, text, embedding (blob) | Search unit |
| `schedules` | agent_id, cron, timezone, input, enabled, next_run_at, last_run_id | Loco scheduler drives enqueue |
| `datasets` | name, description | Eval cases |
| `eval_cases` | dataset_id, input, expected, rubric (json), source_run_id | From runs or hand-written |
| `eval_runs` | dataset_id, agent_version_id, status, score, summary (json) | |
| `eval_results` | eval_run_id, eval_case_id, output, passed, score, judge (json) | |
| `settings` | key, value (json) | Global knobs |

**Version config (`agent_versions.config`)** holds the orchestration config, so one table serves every orchestration shape:

```json
{ "kind": "single" }
{ "kind": "workflow", "steps": [{"agent_id": "...", "mode": "sequential"}] }
{ "kind": "router", "sub_agents": ["..."], "transfer": "llm" }
{ "tools": ["calculator", "http_fetch", "kb:docs"], "approval": ["shell_exec"], "sandbox": {"memory_mb": 128, "fuel": 100000000} }
```

---

## 5. Functional requirements

Requirement IDs are stable; tasks reference them. An FR describes a capability, not the order it is built in: §8 fixes the order, and an FR that lands in a later version keeps its number and its text.

### 5.1 Agent authoring — FR-100

- **FR-101** Create, edit, archive an agent. Name unique per instance; slug used in URLs.
- **FR-102** Editing any field creates a new immutable `agent_version`; the previous version remains runnable and readable.
- **FR-103** Version fields: instructions (system prompt), model, temperature/max tokens, tool allowlist, max steps, budget, orchestration config.
- **FR-104** Validation before save: model exists in provider catalog, tool names resolve, orchestration references resolve, budget > 0, max steps within global cap.
- **FR-105** Version history screen: list, diff against previous version (text diff for instructions, field-level for config), "run this version" action.
- **FR-106** Duplicate an agent and duplicate a version.

### 5.2 Execution engine — FR-200

- **FR-201** A run executes the ReAct loop: build request → provider call → record event → execute requested tools → record results → repeat until a final answer or a limit.
- **FR-202** Every event is persisted before the next step; a run can be reconstructed from `events` alone.
- **FR-203** Limits: `max_steps`, wall-clock timeout, token budget, USD budget. Hitting a limit ends the run with a specific status (`budget_exceeded`, `timed_out`, `max_steps`), never a generic failure.
- **FR-204** Tool execution errors are captured as error observations and fed back to the model.
- **FR-205** Cancellation: operator cancels a queued or running run; the loop checks a cancel flag between steps and inside streaming reads.
- **FR-206** Structured output: an agent version may declare a JSON schema; the loop injects a `final_answer` tool and terminates only on its successful call.
- **FR-207** Retries: provider 429/5xx retried with exponential backoff and jitter, capped; retries are visible in the trace.
- **FR-208** Idempotent claim: a worker transitions `queued → running` atomically; a second worker on the same run is a no-op.
- **FR-209** Stuck-run recovery: runs without a heartbeat beyond a threshold return to `queued` or fail with a diagnostic.

### 5.3 Providers — FR-300

- **FR-301** One adapter for any OpenAI-compatible `/chat/completions` endpoint, including streaming SSE.
- **FR-302** Parse and emit tool calls, tool results, and usage (prompt/completion tokens) from streaming and non-streaming responses.
- **FR-303** Provider records: base URL, API key (encrypted at rest), default model, optional per-model price table for cost estimation.
- **FR-304** Errors are classified (auth, rate limit, context length, malformed response, network) and surfaced with the provider body, redacted.
- **FR-305** No provider secret ever appears in a run event, log line, or UI response.

### 5.4 Tools — FR-400

- **FR-401** Unified `Tool` contract: name, description, JSON schema, async execute with context access.
- **FR-402** Built-ins: calculator, HTTP fetch (SSRF-safe), file read/list and zip archive extraction within an allowed root, current time.
- **FR-403** MCP client: connect to stdio and HTTP MCP servers, list tools, expose them to an agent under a namespaced name, call them with timeout.
- **FR-404** Per-agent tool allowlist; a tool not on the list cannot be called even if the model emits its name.
- **FR-405** Tool schema sent to the model is generated from the Rust definition, not hand-written JSON.
- **FR-406** Skills: a skill directory with `SKILL.md`; only name + one-line description enters the prompt, full instructions are read on demand.
- **FR-407** WASM tools: register a `.wasm` module as a tool with declared input schema; executed in the sandbox (FR-800).

### 5.5 Sessions and memory — FR-500

- **FR-501** A session groups runs for one agent into a conversation; new run in a session receives prior messages subject to context policy.
- **FR-502** Context strategies, configurable per agent version: sliding window, tool-result compaction, summarization, hierarchical (recent full + older summary).
- **FR-503** Token counting per request with a configurable estimator; the trace records estimated vs provider-reported tokens.
- **FR-504** Long-term memory: extract structured memories from a finished run, deduplicate, store with embedding, retrieve by similarity.
- **FR-505** Memory is injectable either as a tool (`recall`) or automatically before each provider call; per-version toggle.
- **FR-506** Session screen: message history, compaction/summary state, memories written, memory search.

### 5.6 Human-in-the-loop — FR-600

- **FR-601** A tool can be marked as requiring approval (per version, per tool).
- **FR-602** On a gated call the run transitions to `waiting_approval` with the pending tool call and arguments persisted; the worker exits without consuming a step.
- **FR-603** Approvals inbox lists pending items with run, agent, tool, arguments, and age.
- **FR-604** Approve resumes the run by enqueuing it again; deny records the denial as the tool observation and lets the model continue.
- **FR-605** Decision is attributable (`decided_by`) and immutable; a decided approval cannot be re-decided.
- **FR-606** Approval timeout (configurable) expires the request and resumes with a timeout observation.

### 5.7 Retrieval — FR-700

- **FR-701** Knowledge base CRUD; documents uploaded through the UI (PDF, text, markdown, CSV, JSON) with size cap.
- **FR-702** Ingest pipeline: extract text → chunk (configurable size/overlap) → embed → store chunks; status visible per document.
- **FR-703** Search: cosine similarity over stored embeddings, top-k with score threshold; keyword fallback via SQLite FTS5.
- **FR-704** A knowledge base is attachable to an agent version as a tool (`search_knowledge`), returning cited chunks (document + ordinal).
- **FR-705** Re-ingest and delete are supported; deleting a knowledge base detaches it from versions without breaking history.

### 5.8 Planning and reflection — FR-800

- **FR-801** Planning tool: model records an ordered plan in context; plan state is visible in the trace and UI.
- **FR-802** Reflection tool: on tool error or repeated step, model can record a failure analysis and a revised approach.
- **FR-803** Both are opt-in per agent version and add no code path to the core loop beyond ordinary tool calls.

### 5.9 Sandbox — FR-900

- **FR-901** WASM execution via wasmtime: no network, no host filesystem by default, explicit read/write mounts only.
- **FR-902** Resource limits per instance: memory (default 128 MB), fuel (instruction budget), wall-clock epoch timeout.
- **FR-903** A `run_wasm` tool lets an agent execute a registered module with JSON input/output.
- **FR-904** Sandbox failures (trap, OOM, timeout) return as tool errors with a classified reason.
- **FR-905** Workspace concept: a run-scoped directory exposed to file tools and WASM mounts, cleaned per retention policy.

### 5.10 Multi-agent — FR-1000

- **FR-1001** Workflow orchestration: sequential, parallel, loop, defined in the agent version config, composed from existing agents.
- **FR-1002** Agent-as-tool: an agent is callable as a tool, returning only its final output; child runs link via `parent_run_id`.
- **FR-1003** Transfer: the model routes control to a sub-agent; the child receives shared context and continues the conversation.
- **FR-1004** Agent tree integrity: names unique within a tree; cycles rejected at save time.
- **FR-1005** Parent run trace shows child runs nested and collapsible.
- **FR-1006** A2A: expose an agent over the A2A protocol (agent card + task request/response) and call remote A2A agents as tools.

### 5.11 Triggers and schedules — FR-1100

- **FR-1101** Manual run from the UI with an input payload.
- **FR-1102** Cron schedule per agent (standard 5-field cron, timezone-aware), enabled/disabled, shows next run.
- **FR-1103** Scheduler enqueues a run with `trigger: schedule`; missed windows are not backfilled (documented).
- **FR-1104** Pause/resume a schedule; duplicate suppression so one window produces at most one run.

### 5.12 Observability and evaluation — FR-1200

- **FR-1201** Every run, step, provider call, and tool call is a span with duration and attributes; export via OTLP when configured.
- **FR-1202** Dashboard: runs by status, tokens and USD per day, p50/p95 run duration, queue depth, failure count.
- **FR-1203** Datasets: create cases from a run (input + expected output + failure taxonomy tag) or manually.
- **FR-1204** Rubrics: pass/fail first, optional graded criteria; stored per case.
- **FR-1205** Eval run: run a dataset against an agent version in the background; per-case pass/fail, aggregate score, cost.
- **FR-1206** LLM-as-judge: rubric-based judging with a configurable judge model; judge output stored with rationale.
- **FR-1207** Regression gate: a CLI task (`kennel eval gate`) exits non-zero when score drops below a threshold; documented for CI use.

### 5.13 Platform UI — FR-1300

Server-rendered Tera + Turbo over SSE; no JS build step. Pages:

- **FR-1301** Dashboard — agents, recent runs, queue depth, spend today.
- **FR-1302** Agents index / new / edit / versions / duplicate.
- **FR-1303** Runs index with filters (agent, status, trigger, date) and run detail: ordered timeline, tool calls with arguments and results, token and cost per step, nested child runs, live updates while running.
- **FR-1304** Approvals inbox with approve/deny.
- **FR-1305** Sessions index and detail.
- **FR-1306** Knowledge bases, document upload, ingest status, search preview.
- **FR-1307** Schedules index and edit.
- **FR-1308** Datasets and eval runs with scorecards.
- **FR-1309** Settings: providers, MCP servers, tools, API tokens, global limits.
- **FR-1310** Every list is paginated server-side; every mutating form is CSRF-protected.

### 5.14 Authentication and access — FR-1400

- **FR-1401** Email + password login for the UI (Loco auth), session cookie.
- **FR-1402** API tokens for CLI/automation: create, name, show once, revoke, last-used timestamp.
- **FR-1403** All UI and JSON routes require authentication except login and static assets.
- **FR-1404** Failed-login rate limit.

### 5.15 Budgets — FR-1500

- **FR-1501** Budget per agent version (`max_tokens`, `max_cost_usd`) and global daily cap.
- **FR-1502** Cost computed from the provider price table; unknown price falls back to tokens-only enforcement and is flagged.
- **FR-1503** Enforcement happens before each provider call using spend-so-far + an estimate; exceeding stops the run with `budget_exceeded`.
- **FR-1504** Dashboard and run detail show spend; a settings screen shows the global cap and today's total.

---

## 6. Non-functional requirements

### 6.1 Resource budget (2 GB VPS, 1–2 vCPU)

| Component | Target |
|---|---|
| Server process, idle | ≤ 120 MB RSS |
| Server + worker, one active run | ≤ 250 MB RSS |
| Per concurrent run overhead (no WASM) | ≤ 8 MB |
| Per WASM instance | ≤ memory cap (default 128 MB), one per run |
| Default concurrent runs | 2 (configurable) |
| Cold start to serving | ≤ 1 s |
| Release binary (stripped, LTO) | ≤ 40 MB |
| SQLite database growth | ≤ 2 KB per typical event; retention policy mandatory |

Rules: no Redis, no Postgres, no Node at runtime, no local inference, no unbounded in-memory event buffers.

### 6.2 Reliability

- A crash mid-run loses at most the current step; the run is recoverable from `events`.
- Worker jobs are claimed atomically; duplicate execution is prevented.
- Migrations run on boot and are reversible where feasible.
- Backups documented with Litestream (WAL shipping) to local path or S3-compatible storage.

### 6.3 Performance

- Persisting an event: ≤ 5 ms p95.
- SSE event delivery to UI: ≤ 1 s after persistence.
- Run list query: ≤ 100 ms p95 with 100k runs.
- No query may load all events for a run into memory except the run detail view, which paginates after 500 events.

### 6.4 Security

- Provider keys encrypted at rest with a master key from the environment; decrypted only in the provider adapter.
- UI: HttpOnly, SameSite=Lax cookie; CSRF protection on all forms; no inline secrets in HTML.
- HTTP fetch tool: block private/link-local/metadata IPs, cap redirects, response size, and timeout.
- WASM: no network, explicit mounts, fuel + memory + epoch limits.
- Tool allowlist enforced at call time, not only at prompt build time.
- Tool output treated as untrusted text in prompts; gated tools for anything mutating.
- Logs redact authorization headers, API keys, and approval payloads marked secret.

### 6.5 Maintainability

- `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, `cargo test` clean on every task.
- No module outside the platform layer depends on Loco or SeaORM, once the platform exists at v0.8. Before v0.8 there is no Loco or SeaORM dependency at all.
- Every requirement above maps to at least one task in `docs/tasks.md`.
- Once the platform exists (v0.8), schema changes ship with a migration and an update to `docs/architecture.md`.

---

## 7. Technical direction

### 7.1 Stack

The runtime, HTTP client, serialization, MCP and sandbox rows are used from v0.1–v0.7. The platform rows (web shell, ORM, store/queue) are added at v0.8; nothing before that depends on them.

| Concern | Choice |
|---|---|
| Web / app shell (v0.8) | Loco 1.4 (axum 0.8), Tera views, Turbo Streams over SSE |
| ORM / migrations (v0.8) | SeaORM 2.0 via Loco |
| Store / queue / cache (v0.8) | SQLite (WAL) + Loco SQLite queue + database cache |
| Runtime | tokio, reqwest, serde, schemars |
| MCP | hand-written stdio JSON-RPC 2.0 client in `src/mcp.rs` (v0.2–v0.7); replaced by `rmcp` for stdio + HTTP at T-v08-09 ([ADR 0004](adr/0004-mcp-client.md)) |
| Sandbox | `wasmtime` + WASI |
| Telemetry | `tracing` + OTLP exporter (feature-gated) |
| Embeddings | OpenAI-compatible `/embeddings` endpoint |
| Vector search | Embeddings stored as BLOB, cosine computed in Rust; revisit `sqlite-vec` only if chunk count exceeds ~50k |

### 7.2 Module layout

One binary crate until the platform lands. Modules appear in the order the versions need them; nothing is created before the version that uses it.

```
kennel/
├── Cargo.toml
├── src/
│   ├── main.rs          # CLI entry: ask, config, tool, corpus, session, run, eval
│   ├── config.rs        # environment, key, base URL, model
│   ├── provider/        # HTTP client, LlmRequest/LlmResponse
│   ├── tools/           # definitions, registry, built-ins, MCP
│   ├── context/         # content items, events, ExecutionContext
│   ├── agent/           # run/step/think/act, structured output
│   ├── rag/             # ingest, chunk, embed, search, citations
│   ├── memory/          # sessions, context strategies, long-term memory
│   ├── planning/        # plan and reflect tools
│   ├── sandbox/         # wasmtime, workspace, skills
│   ├── orchestrator/    # workflows, agent-as-tool, transfer, A2A
│   └── eval/            # datasets, rubrics, judge, gate
└── platform/            # from v0.8: HTTP, views, auth, store, workers
```

Direction: `platform` may use any module; no module may use `platform`; `main` wires the CLI. When the platform lands at v0.8, the modules that have become the framework move to crates by capability — not before (§8, ADR 0002).

### 7.3 Run lifecycle

This lifecycle applies from v0.8, when a run is a database row driven by a worker. Before that a run is one process, the event log is in memory and the CLI prints it.

```
queued ──claim──▶ running ──step──▶ running ──final──▶ succeeded
                    │  │
                    │  ├──limit/budget/error──▶ failed | budget_exceeded | timed_out
                    │  └──gated tool──▶ waiting_approval ──approve──▶ queued
                    └──cancel──▶ cancelled
```

- Worker payload is `run_id` only; everything else is read from the database.
- Each step: load context from events → build curated request → call provider (streaming) → append events → execute tools → append events → recompute usage.
- Resume after approval re-enters the loop with the same context; the approved tool result is appended, not re-requested.

### 7.4 Streaming to the UI

From v0.8, an SSE endpoint tails `events` for a run by `(run_id, seq > cursor)`, polling every 500 ms. This works whether the worker is in the same process or a separate one, and avoids a fan-out layer we cannot afford on 2 GB. Before v0.8 the only consumer is the CLI, which prints events as they are appended.

### 7.5 Data flow invariant

Once the store exists (v0.8), no database write transaction may span a network call to a model provider or a tool. Events are appended and committed individually.

---

## 8. Releases

Every version below is **usable on its own** and tagged. The order is a dependency order: a version ships only what its own gate can exercise, and no version is a horizontal layer that needs the next one to be useful.

| Version | Ships | Gate |
|---|---|---|
| v0.1 | binary `kennel`, config/secrets, one OpenAI-compatible chat call, `kennel ask "<prompt>"` printing the answer and token usage | `kennel ask "What is 2 + 2?"` prints `4` and a `tokens: prompt=… completion=…` line |
| v0.2 | tool definition + JSON schema, built-in tools, tool-call round trip, stdio MCP client | `kennel ask "What is 1234 * 5678? Use the calculator."` prints the `calculator` call, `7006652`, then the answer |
| v0.3 | `ExecutionContext`, event log, ReAct loop, CLI trace, max-steps and error-as-observation | `kennel ask "<multi-step question>" --trace` prints at least three ordered steps and one final answer |
| v0.4 | RAG: ingest, chunk, embed, cosine + FTS fallback, citations | `kennel corpus add tests/fixtures/corpus --name demo` then `kennel ask "<question from the corpus>" --corpus demo` prints an answer citing `file#chunk` |
| v0.5 | sessions, context strategies, long-term memory | `kennel ask --session demo "What is my name?"` prints the name after a fresh process |
| v0.6 | plan and reflect tools | `kennel ask "<task>" --plan --reflect --trace` prints the plan and a recovered failure |
| v0.7 | sandbox, workspace, skills | `kennel sandbox run fixtures/wordcount.wasm --input '{"text":"a b c"}'` prints the result and `fuel_used=…` |
| v0.8 | multi-agent workflows + **platform begins**: persistence, run/event store, dashboard, auth, budgets, approvals, schedules, HTTP MCP transport | `kennel runs tree <parent-id>` prints the parent run and its three children |
| v0.9 | datasets, rubrics, LLM judge, regression gate | `kennel eval gate --dataset smoke --version 3 --min-score 0.8` exits 1 and names the failing case |
| v1.0 | retention, container, backup, soak, hardening | `kennel soak --hours 24` prints `soak ok` with peak RSS inside the budget; `kennel backup restore --verify` prints `checksum ok` |

**FTS note.** v0.4's keyword fallback is an inverted index with the same query contract; the SQLite FTS5 form lands at v0.8 with the platform store (ADR 0003). The capability is in v0.4, the engine is in v0.8.

### 8.1 Why this order

- The ordering rule is the same at every step: build only what the next capability needs, and end the version in a command that runs. Every tag is therefore a program, not a scaffold.
- v0.1 is one API call, because a CLI answer needs a provider call and nothing else. It proves the key, the endpoint and the usage line before any abstraction exists.
- v0.2 adds tools, because a tool round trip needs the model call from v0.1 plus a simple loop: send definitions, execute the call, feed the result back. That loop is deliberately minimal and is replaced in v0.3.
- v0.3 replaces it with the real `Agent` in dependency order: context, then the tool abstraction, then the communication layer, then run/step. Each of the four is what the next one is written against.
- v0.4–v0.7 each extend the same loop: retrieval needs messages to cite into, memory needs sessions to carry them, planning needs the loop's step to observe and revise, and the sandbox needs the tool contract to be callable.
- v0.8 adds multi-agent orchestration and starts the platform in the same release, because a tree of runs, costs and pending approvals is the first thing that cannot be operated from a terminal. The platform is therefore the last thing built, not the first.
- v0.9 measures what exists — ordered traces, a store, and runs to turn into cases. Evaluation could not have been built earlier: there were no runs to measure.
- v1.0 adds no capability; it makes the existing system survive a day, a restart and a disk.

### 8.2 Release policy

- One tag per version: `v0.x.0` and `v1.0.0`, with a CHANGELOG entry naming the version gate and what was deferred.
- A version ships only when its gate command runs from a clean checkout using only documented steps.
- Every task in `docs/tasks.md` carries a Proof and a Mock; a version whose tasks lack either is not ready to tag.
- A version may ship **less** than planned, never half of a feature. Deferred work moves to the next version explicitly.
- Schema changes are additive within a minor version; destructive changes need a migration path documented in the tag. Before v0.8 there is no schema.
- The owner signs off each tag against its gate; the PRD is re-read at sign-off because planned scope goes stale.
- v1.0 is not a feature release. It is the first tag we call stable.

---

## 9. Success metrics

- Agent parity: passes the GAIA benchmark tasks at the same rate as a reference implementation with the same model and tools.
- Version usability: every tag meets its §8 gate on a clean checkout, using only documented steps, and every task in it carries a pasted proof.
- Backward compatibility: the v0.1 CLI path still works at v1.0.
- Operability: from v0.8, any run's full trace is visible in the UI within 1 s of each step completing.
- Cost control: no run exceeds its configured budget by more than one provider call's estimate.
- Reliability: 24-hour soak with scheduled runs, zero stuck runs, RSS within §6.1.
- Recovery: a run killed mid-step resumes or fails cleanly, never duplicates a tool side effect.
- Authoring loop: prompt edit → new version → run → compare, under 2 minutes of operator time.

---

## 10. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Building abstractions before they run | Unverified code — the reason the first tree was deleted | Incremental order: no module before the version that uses it; every task ships a command and a test; no type nobody uses yet |
| Full scope in one v1 | Long timeline, half-finished features | Vertical releases: v0.1 is one call, each version adds one capability, the platform starts only when orchestration needs it |
| Loco / SeaORM 2.0 instability | Upgrade breakage | Framework arrives only at v0.8 and is confined to `platform/`; pin minor versions; upgrade check at each sign-off |
| SQLite single writer | Lock contention under writes | Short transactions, event-per-commit, separate queue file, `busy_timeout`, single server process |
| WASM tooling immaturity | Sandbox escape or unusable limits | wasmtime only, no host functions, explicit mounts, limits tested with adversarial modules |
| A2A spec drift | Rework | Subset fixed by §11 decision 2; T-v08-03 pins the revision and records it in an ADR |
| Embedding cost and quality | Expensive or poor retrieval | Batch ingest, cap document size, store model name per KB, allow re-embed |
| Prompt injection via tool output | Unsafe actions | Allowlist, approvals for mutating tools, untrusted-content labeling, no auto-exec of model output |
| Event table growth | Disk and query cost | Retention policy, pagination, archive completed runs to a separate SQLite file |

---

## 11. Resolved decisions

Approved by the owner. These are no longer questions; implementation follows them. Factual unknowns that a spike must measure are listed separately at the end.

1. **Embeddings** — a knowledge base inherits the default provider and may override it. `knowledge_bases` stores a nullable `provider_id`, plus `embedding_model` and dimensions. No separate embedding-only provider type.
2. **A2A** — v0.8 ships the subset: agent card, task send, task get. The task that builds it (T-v08-03) pins the spec revision and the exact subset; anything outside it is deferred with no compatibility promise.
3. **WASM tools** — upload-only `.wasm` with a documented JSON input/output ABI. No guest SDK crate until a real need appears.
4. **Approval notifications** — UI only for v1.0. No email or webhook is sent when a run waits for approval. The Loco mailer stays wired for account email (welcome/reset) and is simply not used by the run pipeline.
5. **Retention** — events kept 90 days, then completed runs archived to a second SQLite file. Retention is configurable; these are the defaults.
6. **Judge model** — eval judging uses a separate, configurable model, defaulted independently of the agent under test.

### Spike-owned facts (not owner decisions)

These are measurements or external facts, resolved inside the named task and recorded in an ADR. No owner input needed.

| Fact | Task |
|---|---|
| Embedding endpoint response shape, batch limits, dimensions | T-v04-02 |
| A2A revision and conformance surface | T-v08-03 |
| wasmtime limits, guest ABI details, per-instance RSS | T-v07-01 |
| PDF/text extractor choice | T-v04-01 |
| Live-update mechanism (SSE tail vs Turbo refresh) | T-v08-05 |

---

## 12. Acceptance criteria (v1)

- [ ] Every §8 gate has been run from a clean checkout and its output is linked.
- [ ] Every task in `docs/tasks.md` has a committed mock test and a pasted proof.
- [ ] FR-101…FR-1504 implemented; each FR maps to at least one task.
- [ ] `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` pass.
- [ ] One binary runs on a 2 GB VPS with SQLite only; documented install, backup, upgrade.
- [ ] A new operator can, using only the UI: create an agent, attach a tool and a knowledge base, run it, approve a gated call, schedule it, and read an eval scorecard.
- [ ] A run's trace is complete, ordered, and contains no secrets.
- [ ] Budget enforcement demonstrably stops a run before exceeding the cap.
- [ ] A failed run becomes a dataset case, and the eval gate blocks a regression.

# Architecture — Kennel

- **Status:** v0.1–v0.4 are complete on disk — the binary, config, the provider call, tools, the ReAct agent, the corpus and its embeddings; v0.5 is in progress — T-v05-01 (context strategies) is on disk, and sessions and long-term memory follow; v0.6 and later are target design, still built in version order.
- **Scope:** this file is the home for *how*. `docs/prd.md` is *what* and *why*. `docs/tasks.md` is *when* and *proof*.
- **Decisions:** [ADR 0001](adr/0001-stack.md) stack · [ADR 0002](adr/0002-crate-boundaries.md) one binary until v0.8 · [ADR 0003](adr/0003-sqlite-only.md) SQLite only · [ADR 0004](adr/0004-mcp-client.md) hand-written MCP client · [ADR 0005](adr/0005-pdf-extraction.md) PDF extraction with `pdf-extract` · [ADR 0006](adr/0006-embeddings.md) embeddings and vector search · [ADR 0007](adr/0007-context-assembly.md) context assembly.

The module map describes what exists; each contract names the version that builds it, so a later section is still a target. If a section and `docs/tasks.md` disagree, the task file wins.

---

## 1. Module layout

One binary crate. Modules appear as the versions need them; nothing is created before the version that uses it.

| Module | Version | Responsibility |
|---|---|---|
| `config` | v0.1 | environment, key, base URL, model; redaction |
| `provider` | v0.1 → v0.3 | HTTP chat call; later `LlmRequest`/`LlmResponse` and message assembly |
| `tools` | v0.2 → v0.4 | definitions, schema generation, registry, built-ins, the three confined file tools, the run-scoped `search_knowledge`, MCP adapter |
| `context` | v0.3 | content items, events, `ExecutionContext`, fold |
| `agent` | v0.3 | `run`/`step`/`think`/`act`, structured output |
| `callbacks` | v0.4 | before/after tool hooks, the CLI approval prompt and the 64 KiB result cap |
| `rag` | v0.4 | ingest, chunk, embed through `/embeddings`, cosine search (`kennel search` and the `search_knowledge` tool's default path), keyword fallback, citations |
| `state` | v0.4 | the CLI state file: directory resolution, pragmas, corpus schema and its in-place migration |
| `memory` | v0.5 | context strategies (`Policy`, the pure `build_request`, `ContextOptimizer` as a before-LLM hook); sessions and long-term memory follow |
| `planning` | v0.6 | plan and reflect tools |
| `sandbox` | v0.7 | wasmtime, workspace, skills |
| `orchestrator` | v0.8 | workflows, agent-as-tool, transfer, A2A |
| `eval` | v0.9 | datasets, rubrics, judge, gate |
| `platform` | v0.8 | HTTP, views, auth, store, workers, schedules |

Direction, from the first task to v0.7:

```
main ──▶ config, provider, tools, context, agent, callbacks, rag, state, memory,
         planning, sandbox, orchestrator, eval
```

`main` wires the CLI. No module depends on `main`, and no module reads CLI arguments.

At v0.8 the platform is added beside the modules:

```
platform (HTTP, views, auth, store, workers)
   │
   ├──▶ orchestrator, eval, rag, sandbox, memory, planning, agent, tools, provider, context
   └──▶ config

main ──▶ platform serve | CLI subcommands
```

`platform` may use any module. No module may use `platform`. This is the one boundary that must hold from the first platform commit, because it is what keeps the agent testable without a server.

**The split happens at v0.8, not before** (ADR 0002): the modules that have become the framework move to crates by capability, and `platform` stays an application. Until then there is one `Cargo.toml` and one `src/`.

### File-tool root

`tools::files` is the single place the file tools' root is resolved: one root per call, canonicalized per call, and no CLI flag anywhere in the binary. What follows from resolving it from the process rather than from an operator argument is the blast radius, and the decision is to keep it: with no override set, the root is whatever the process can already reach, so a run started inside a directory reads that directory — a `.env`, a state file placed in the tree, the project's source — through `read_file`, and `unzip_file` writes there, because the write tool is offered to the agent loop in every run, ungated. Confining a run today is the operator's `KENNEL_FILE_ROOT`, and that is the whole of the control. The opt-in approval prompt (T-v04-06) is the first point at which a run can be made to ask before `unzip_file` writes — `--approve` names the tools it should stop on — but it gates nothing by default, so a run that names no tools still writes, and the exposure is the operator's to narrow rather than the tool's to refuse.

### Tool callbacks

`callbacks` is the one place a tool call is bracketed: `before_tool` can deny a call before it runs, `after_tool` rewrites its observation, and the default cap is 65 536 bytes including `\n… [truncated]`. A successful call to the configured output tool is exempt from `after_tool`: its result is the run's answer, so a schema-validated payload is never cut. `--approve` names the tools the CLI gates behind one stdin `y/N` prompt; only `y`/`yes` approve, and EOF or a read failure denies. `Approval` is installed only when `--approve` names at least one tool; an ungated run keeps the default cap. A denial is an ordinary `ToolStatus::Error` result with the text `denied by operator`, not a new content variant and not a run status, so §4's three content items are unchanged and the same process continues. Nothing is gated by default: a run that names no tools writes, reads and unzips exactly as before, and the operator narrows that exposure rather than the tool refusing it.

## 2. Planned, by version

Rows for v0.1–v0.4 describe what is on disk; later rows are planned.

| Component | Version | Task |
|---|---|---|
| Binary, `--version`/`--help`, CI (fmt, clippy, test) | v0.1 | T-v01-01 |
| Config precedence, key redaction, fail-fast | v0.1 | T-v01-02 |
| Provider client, error classification | v0.1 | T-v01-03 |
| `kennel ask`, usage line | v0.1 | T-v01-04 |
| Numbered trace lines for one call | v0.1 | T-v01-05 |
| Tool definition, generated schema, calculator | v0.2 | T-v02-01 |
| Registry, allowlist, dispatch | v0.2 | T-v02-02 |
| Tool-call round trip | v0.2 | T-v02-03 |
| MCP client, namespaced tools | v0.2 | T-v02-04 |
| `http_fetch` with SSRF guards, `current_time` | v0.2 | T-v02-05 |
| Content items, events, `ExecutionContext` | v0.3 | T-v03-01 |
| One `Tool` trait for local and MCP tools; execute receives the `ExecutionContext` | v0.3 | T-v03-02 |
| `LlmRequest`/`LlmResponse`/client | v0.3 | T-v03-03 |
| `Agent` run/step/think/act | v0.3 | T-v03-04 |
| Step-grouped trace, max steps, error-as-observation | v0.3 | T-v03-05 |
| Structured output via `final_answer` | v0.3 | T-v03-06 |
| Multi-step golden run | v0.3 | T-v03-07 |
| Corpus ingest, chunk, PDF text | v0.4 | T-v04-01 |
| Embeddings, cosine search | v0.4 | T-v04-02 |
| Keyword fallback (FTS5 at v0.8) | v0.4 | T-v04-03 |
| `search_knowledge` with citations | v0.4 | T-v04-04 |
| File tools: list, read, unzip | v0.4 | T-v04-05 |
| Tool callbacks and CLI approval | v0.4 | T-v04-06 |
| Context strategies | v0.5 | T-v05-01 |
| Token counting | v0.5 | T-v05-02 |
| Sessions | v0.5 | T-v05-03 |
| Pause/resume of a pending tool call | v0.5 | T-v05-04 |
| Long-term memory | v0.5 | T-v05-05 |
| Recall | v0.5 | T-v05-06 |
| Planning tool | v0.6 | T-v06-01 |
| Reflection tool | v0.6 | T-v06-02 |
| Failure-recovery fixture | v0.6 | T-v06-03 |
| Plan/reflect integration | v0.6 | T-v06-04 |
| Sandbox and `run_wasm` | v0.7 | T-v07-01 |
| Trap classification and limits | v0.7 | T-v07-02 |
| WASM module as a tool | v0.7 | T-v07-03 |
| Workspace and file tools | v0.7 | T-v07-04 |
| Skills | v0.7 | T-v07-05 |
| Workflows | v0.8 | T-v08-01 |
| Agent-as-tool, transfer, agent tree | v0.8 | T-v08-02 |
| A2A server and client | v0.8 | T-v08-03 |
| Platform schema, store, auth | v0.8 | T-v08-04 |
| Worker, live trace, cancel, recovery | v0.8 | T-v08-05 |
| Dashboard, run tree, screens | v0.8 | T-v08-06 |
| Budgets and schedules | v0.8 | T-v08-07 |
| Approvals inbox and expiry | v0.8 | T-v08-08 |
| MCP client replaced by `rmcp` (stdio + HTTP) | v0.8 | T-v08-09 |
| Spans and OTLP | v0.9 | T-v09-01 |
| Metrics | v0.9 | T-v09-02 |
| Datasets and cases | v0.9 | T-v09-03 |
| Rubrics and eval runner | v0.9 | T-v09-04 |
| LLM judge | v0.9 | T-v09-05 |
| Eval UI and regression gate | v0.9 | T-v09-06 |
| Retention, archive, perf harness | v1.0 | T-v10-01 |
| Container and backup | v1.0 | T-v10-02 |
| 24-hour soak | v1.0 | T-v10-03 |
| Hardening and release | v1.0 | T-v10-04 |

## 3. Run lifecycle

**Built at:** v0.8. Before that a "run" is one process with three outcomes — `ok`, `max_steps`, `failed` — printed to the terminal as `status=<outcome> steps=<n>`; the cap is its own status and keeps the last working turn's text as partial output. At v0.3 the `Agent` owns that process's loop: `run` appends the user's input, calls `step` until the folded log yields a final answer or the cap stops it, and reports each event through a callback; the CLI only renders what it reports (T-v03-04, T-v03-05).

Statuses: `queued`, `running`, `waiting_approval`, `succeeded`, `failed`, `cancelled`, `budget_exceeded`, `timed_out`, `max_steps`. The last six are terminal.

**The worker payload is `run_id` and nothing else.** Every input — agent version, input payload, budget, tool allowlist — is read from the database when the job runs. No snapshot travels through the queue.

| From | To | Trigger | Performed by | Notes |
|---|---|---|---|---|
| — | `queued` | run row inserted and job enqueued (FR-1101, FR-1103) | controller / scheduler | no execution in the request path |
| `queued` | `running` | atomic claim (FR-208) | worker | single conditional `UPDATE … WHERE id = ? AND status = 'queued'`; 0 rows affected means another worker owns it and the job exits silently |
| `queued` | `running` | retry after a crash or a stuck run (FR-209) | worker | same conditional update; no separate code path |
| `queued` | `cancelled` | operator cancels a queued run (FR-205) | UI / API | the job, when it runs, finds a non-`queued` row and exits without claiming |
| `running` | `running` | loop iteration (FR-201) | worker | no status write; only events are appended |
| `running` | `waiting_approval` | gated tool call (FR-602) | worker | approval row + `approval.requested` committed, then the worker returns; no step consumed |
| `waiting_approval` | `queued` | approve (FR-604) | UI controller | decision committed, then re-enqueue `run_id`; the approved result is appended on resume, the tool is not re-requested |
| `waiting_approval` | `queued` | deny (FR-604) | UI controller | same re-enqueue; the denial is the tool observation for the model |
| `waiting_approval` | `queued` | expiry (FR-606) | scheduled task | same re-enqueue; the timeout is the tool observation |
| `running` | `succeeded` | final answer, or successful `final_answer` call when a schema is configured (FR-201, FR-206) | worker | emits `run.finished` |
| `running` | `max_steps` | step cap reached (FR-203) | worker | specific status, not `failed` |
| `running` | `budget_exceeded` | token or USD budget exceeded before a provider call (FR-203, FR-1503) | worker | specific status; amount spent recorded |
| `running` | `timed_out` | wall-clock timeout (FR-203) | worker | specific status |
| `running` | `failed` | the loop cannot continue — provider error after retries, unrecoverable state | worker | tool errors never take this edge (principle 4) |
| `running` | `cancelled` | cancel flag observed between steps or inside a stream read (FR-205) | worker | partial output kept |
| `running` | `queued` | no heartbeat past the threshold (FR-209) | startup recovery task | requeue, not reset: the event log is untouched |
| `running` | `failed` | no heartbeat past the threshold and evidence of corruption (FR-209) | startup recovery task | `run.finished` carries a diagnostic error |

A run parked in `waiting_approval` has **no cancel path**: FR-205 scopes cancellation to `queued` and `running`, and no worker exists to observe a flag while parked. It is resolved by approve, deny, or expiry (T-v08-08), each of which re-enqueues it as `queued` — where it can then be cancelled.

The event names used in this table (`approval.requested`, `run.finished`) are the v0.8 store's planned names. The content variant for each is defined by the task that adds it in `docs/tasks.md`; §4 lists only what v0.3 ships.

At v0.4 the approval prompt is inline (T-v04-06): there is no `waiting_approval` status, no approval row and no worker. The prompt runs in the same process before the listed tool, a denial is an ordinary `tool_result` observation, and the loop continues to the next request. The parked-run rows above are v0.8.

## 4. Event schema

**Built at:** the types and the in-memory fold at v0.3 (T-v03-01); persistence in the store at v0.8 (T-v08-04). The v0.1 `--trace` lines are log lines, not events; they exist to make the first call observable before the typed event exists at v0.3.

| Field | Type | Rule |
|---|---|---|
| `id` | opaque string | `append` mints a UUIDv4. The fold accepts any string and never orders by it; identity is the pair `(run_id, seq)`. |
| `run_id` | opaque string | the run's identity; every event in one log carries the same value, and the fold rejects a log that mixes two. The store makes it a foreign key at v0.8 (T-v08-04). |
| `seq` | integer | per-run, starts at 1, gapless. The in-memory `append` allocates `events.len() + 1`; the store's `UNIQUE (run_id, seq)` guard and `MAX(seq) + 1` allocation are v0.8 concerns (T-v08-04), not the v0.3 allocator. |
| `author` | enum | `user` \| `agent`, serialized lowercase. The user's input is `user`; everything the agent records — its response and the tool results — is `agent`. |
| `at` | timestamp | UTC, RFC 3339 on the wire; the clock at append. |
| `content` | `[ContentItem]` | a list of one or more tagged items, below; never a secret (FR-305). |

`content` is the whole payload: there is no separate `kind` column and no free-form JSON body. An event carries a list because one agent turn can produce text and tool calls together; the tool results are a second `agent` event in the same step.

| Variant | Shape | Purpose | Version |
|---|---|---|---|
| `Message` | `{ "type": "message", "role", "content" }` | a turn from `system`, `user` or `assistant` (role serialized lowercase) | v0.3 |
| `ToolCall` | `{ "type": "tool_call", "tool_call_id", "name", "arguments" }` | the agent requested a tool; `arguments` is JSON | v0.3 |
| `ToolResult` | `{ "type": "tool_result", "tool_call_id", "name", "status", "content" }` | the tool's outcome: `status` is `success` \| `error`, `content` is a list of output strings | v0.3 |

`ToolResult::content` holds strings rather than nested `ContentItem`s: a tool returns text, and allowing nesting would let one result grow the log without bound.

No variant is introduced between v0.3 and v0.5. Anything after that is owned by the task that adds it in `docs/tasks.md`; this section does not pre-list it. Persisting these rows in the store begins at v0.8 (T-v08-04).

One step appends the agent's response event and, when it requested tools, a second agent-authored event carrying the results. A response is therefore not its own variant: it is an agent-authored event with a `Message` and its `ToolCall`s. The request itself is derived from the log, not stored (T-v05-01, principle 3); the step and the final result are derived too (see §5).

On the wire one assistant message carries the text **and** its tool calls together; `instructions` are the single system message and each `ToolResult` is a `tool`-role message keyed by `tool_call_id` (T-v03-03). `tools` is always present, `[]` included.

Rules:

- **Append-only.** In memory there is no update, no removal and no mutable accessor: `ExecutionContext::events` hands out `&[Event]`. In the store there is no `UPDATE`, no `DELETE` except the retention archive (T-v10-01).
- **No content ever carries a secret** (FR-305): no API key, no authorization header, no decrypted provider credential. The redaction layer (T-v01-02) is the backstop, not the design.
- **Unparseable tool arguments are kept, not dropped.** A `ToolCall` whose `arguments` did not parse — or parsed to something other than an object — stores the raw string. The loop echoes it back verbatim in the assistant turn and answers it with an error `ToolResult` (`invalid arguments: …`) without invoking the tool, so the model can correct itself (T-v03-03).
- **Heartbeats are not events.** They write `runs.heartbeat_at` (FR-209). An idle run must not grow the log.
- **The `ContentItem` enum is closed at v0.3.** An unknown `type` is a parse error, not an "unknown event" row. Forward compatibility is a v0.8 store decision (T-v08-04); nothing at v0.3 promises that a future reader can read today's rows, or the reverse.
- **Terminal status is run state, not v0.3 content.** The status vocabulary is `succeeded`, `failed`, `cancelled`, `budget_exceeded`, `timed_out`, `max_steps` (FR-203); there is no `run.succeeded` / `run.failed` content variant. At v0.3 the outcome is the CLI's `status=… steps=…` line and exit code — `ok` exits 0, `max_steps` and `failed` exit 1 — and the store records the terminal status at v0.8 (T-v08-04).
- **No new variants for capabilities that are ordinary work.** Plan/reflect (FR-801/802), memory recall (FR-505), skills (FR-406), knowledge search (FR-704) and agent-as-tool with child runs (FR-1002) are expressed with `ToolCall`/`ToolResult`; children are linked by `runs.parent_run_id`, not by a variant.

## 5. Reconstruction

**Built at:** v0.3 in memory (T-v03-01); v0.8 from the store (T-v08-04/T-v08-05).

A run is the fold, in `seq` order, of its events into an `ExecutionContext` (FR-202). `from_events` validates that every event carries the same `run_id` and that `seq` runs `1..=N` with no gap and no repeat; a typed error names the offending `seq`. It then derives:

- `current_step` — the number of agent-authored events whose content holds no `ToolResult`. One step appends the response event and, when the agent requested tools, a second agent-authored event with the results, so counting agent events would double-count; counting only the events without a `ToolResult` is the step. It is computed from the log on every read and is not stored, so a live context and a fold of its own log cannot disagree.
- `final_result` — the assistant `Message` of the last event whose content holds neither a `ToolCall` nor a `ToolResult`. An event carrying text *and* a call is a working turn, never the answer.
- `state` — empty at v0.3. The context summary and the index it covers (`context.summary`, `context.covered`) arrive with T-v05-01; spend arrives with T-v05-02; the plan and other state maps arrive with the tasks that own them (T-v06-01, T-v06-02).

This fold is the only source of truth for resume; there is no serializer for the context and no side table it depends on. The `Agent` derives each step's request from the fold and appends the response and its tool results through `ExecutionContext::append`; it holds no request of its own. At v0.5 the loop builds the **full** request from the fold, then offers it to each installed `BeforeLlm` hook (T-v05-01) before rendering it to the wire. A hook may project the request through the pure `build_request(context, policy)`, answer in place of the provider, or fail the run; `build_request` reads the log and never changes it, so the request is still derivable, not stored (principle 3). A summary policy writes its summary text and the covered index into `context.state` (`context.summary`, `context.covered`), which is state, not a new event: the log remains append-only, and the next request is rebuilt from the log plus that cache.

A resumed run (after approval, cancel-check, or crash recovery) continues the same log: the next append takes `MAX(seq) + 1`. That allocation and its `UNIQUE (run_id, seq)` guard are the v0.8 store's behaviour (T-v08-04); the in-memory `append` uses `events.len() + 1`, which is the same rule for a log that starts at 1. A resume never starts a new sequence and never re-emits events it already has.

## 6. Streaming model

**Built at:** CLI at v0.3 (T-v03-05), UI at v0.8 (T-v08-05). v0.1 prints plain log lines and is replaced by the step-grouped trace, not extended.

The CLI trace is `[trace] step=N event=…` on stderr: one line per tool call and its result, which share the step that produced them, and one `provider.response final=true` line when a response ended the run. Before each provider call it prints the request's `context:` line — `context: strategy=… applied=… kept=… dropped=… tokens_est=… threshold=…` — then `[trace] step=N event=provider.request messages=N`; both are stderr-only and appear only under `--trace` (T-v05-01). The step is the same one the log derives, not a second counter. Stdout carries `answer: …`, the summed `tokens:` line and the terminal `status=… steps=…`, so the trace never pollutes the answer.

One log, two consumers, no fan-out.

| Consumer | Version | Mechanism |
|---|---|---|
| CLI trace | v0.3 | the loop prints events to stdout/stderr as they are appended; no database, no HTTP |
| UI live trace | v0.8 | `GET /runs/:id/events/stream?after=<seq>` — SSE, polls the DB every 500 ms, emits rows with `seq > after`, closes on a terminal status |

The SSE handler is a table tail, not a subscriber: it holds no per-run channel and no in-memory buffer, so it works unchanged whether the worker is in the same process or a separate one (PRD §7.4), and two clients attaching at different cursors see the same ordered rows (T-v08-05).

**Invariant:** an event is committed before the next step begins (FR-202). Therefore the stream can never show an event the log does not contain, and a client that disconnects and reconnects at its last `seq` loses nothing.

## 7. Module boundaries

**Built at:** rule 1–2 from v0.1; rule 3 from v0.8.

| # | Rule | Enforced by |
|---|---|---|
| 1 | No module depends on `main` or on CLI parsing | review plus the rule that every library module has a test that constructs it without arguments |
| 2 | No module outside `platform` depends on `platform` | from v0.8: a source check that no file under `src/` outside `platform` mentions `platform::`, plus review |
| 3 | No module outside `platform` depends on Loco or SeaORM, once the platform exists at v0.8 | review now; once the split exists, an inverse dependency check |
| 4 | Tool contracts take the execution context, so a tool never imports the agent loop; `ToolRegistry::run` is the only dispatch path, so a local tool and an MCP proxy are called identically | `tools` depends on `context` (types) only; `agent` depends on both |

Until v0.8 there is one crate, so rules 1–4 are review rules, not build rules. The single mechanical check that exists early is that `cargo test` runs with no server, no database and no network (T-v01-01 and every mock test that follows). When the split happens, rules 2 and 3 become `cargo tree` assertions; ADR 0002 records the split.

The reason rule 3 exists: `platform` is where Loco and SeaORM live, and the modules must stay usable from a plain test binary. A module that names a Loco type is a module that cannot be tested without booting an app, which is the failure this plan exists to avoid.

## 8. Data-flow invariant

**Built at:** v0.8, when there is a database to hold a transaction.

No database write transaction may span a network call to a provider or a tool (PRD §7.5). Each event is appended and committed on its own.

The reason is structural, not stylistic: SQLite has one writer, and the pool is bounded to one writer connection (ADR 0003). A transaction held across a provider call would hold the write lock for the duration of a network round trip — seconds, with retries — blocking every other run, the queue, and the UI. It would also pin the request and response buffers in memory for that whole window on a 2 GB box. So the order is always: call the network outside any transaction, then open a short transaction and append.

Before v0.8 the invariant is trivially true: the CLI holds the event log in memory, prints it, and writes nothing during a provider call.

## 9. Build and layout notes

- **One `Cargo.toml` at the repository root: one binary target plus a library target for the integration tests.** `src/lib.rs` exposes the same modules the binary uses, so `tests/` can call `LlmClient` directly instead of only driving the CLI. `Cargo.lock` is committed because the product is an application. There is no Cargo workspace and no second crate until v0.8.
- **CI has existed since T-v01-01.** `.github/workflows/ci.yml` runs exactly three jobs — fmt, clippy (`-D warnings`), test — on every push to `main` and every pull request. Each later version adds a job only when its gate needs one.
- **The app must run from one binary.** `target/release/kennel --version` works on a machine with no config directory, no database and no service running. Optional state lives under a documented directory (`kennel state dir` prints it) and is created on demand.
- **The platform's cwd constraint applies only from v0.8.** Loco resolves `config/` and `assets/` relative to the process working directory, so the platform must be started from its own directory. Until v0.8 there is no `config/` and no `assets/`.
- **No module may require a build script, a migration at compile time, or a network fetch at test time.** Every mock test in `docs/tasks.md` runs offline; if it cannot, the task's `Mock` is wrong.
- **Docs are part of the build.** A command, flag, file or shape change updates this file and `docs/tasks.md` in the same PR — the task's `Proof` is the one place that shows the expected output.

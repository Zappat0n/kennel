# Kennel — Task Plan

- **Status:** v0.1–v0.4 complete on disk; v0.5 is in progress with T-v05-01 (context strategies) implemented. CI has not run for T-v01-02 through T-v05-01. T-v01-01 (binary skeleton and CI), T-v01-02 (config and secret loading), T-v01-03 (one provider call with a recorded mock), T-v01-04 (`kennel ask`), T-v01-05 (the run's trace lines), T-v02-01 (tool definition, schema and the calculator), T-v02-02 (registry, allowlist and dispatch), T-v02-03 (tool-call round trip in `kennel ask`), T-v02-04 (MCP client and namespaced tools), T-v02-05 (network and time tools), T-v03-01 (`ExecutionContext`, content items and the event log), T-v03-02 (one `Tool` trait for local and MCP tools), T-v03-03 (`LlmRequest`/`LlmResponse`, the wire conversion and errors as values), T-v03-04 (`Agent` with `run`/`step`, which now owns the loop the CLI used to run inline), T-v03-05 (the step-grouped trace, `--max-steps`, error-as-observation and the terminal status), T-v03-06 (`--output <schema.json>` structured output, which injects a `final_answer` tool, forces `tool_choice=required`, validates each call with `jsonschema` and ends the run only on a successful one, so free text is not final) and T-v03-07 (`--replay <file>` replays recorded provider responses through the same parser, runs the real tools, needs no config or network, and a golden trace pins the two-calculator run) and T-v04-01 (corpus ingest and chunking: `.txt`/`.md`/`.markdown`/`.csv`/`.json` read as text, `.pdf` through `pdf-extract`, fixed-size overlapping chunks in the CLI state file, and `corpus add|list|remove`) and T-v04-02 (embeddings and vector search: `corpus add` embeds every chunk through the provider's `/embeddings` in batches of 64, a knowledge base pins its model and vector length, a v0.4-01 state file migrates in place, and `kennel search "<query>" --corpus <name>` prints the top-k by cosine against a score threshold), and T-v04-03 (the keyword fallback: `kennel search "<query>" --corpus <name> --mode keyword` ranks a corpus by the share of the query's distinct terms each chunk holds, needs no provider and works on any corpus, while the default `--mode auto` falls back to it when a vector-ready corpus has no hit at or above the threshold), and T-v04-04 (`search_knowledge`: `kennel ask "<prompt>" --corpus <name>` registers a run-scoped tool that answers through that same default retrieval path with `document#ordinal: snippet` lines or `no hits`, and the agent is instructed to cite exactly what it returns) and T-v04-05 (`list_files`, `read_file` and `unzip_file`, confined to `KENNEL_FILE_ROOT` else the current directory, with a 1 MiB read cap and an archive entry, per-entry and total cap, an overwrite refusal, a duplicate-target refusal, a zip-slip guard and a no-file-entries archive that writes nothing at all) and T-v04-06 (`ToolCallbacks` and the CLI's `--approve` gate: a denied call never runs and becomes the observation the model reads, the built-in `delete_file` is the gated example and touches no file, and every tool observation is capped at 65 536 bytes including its truncation marker, while a successful structured-output answer is kept whole) are implemented on disk. `kennel provider check` makes one real chat call, `kennel provider check --echo-request` prints the request body it would send without any network call, `kennel ask` sends the tool definitions with its request, runs every requested tool through the registry and calls the provider again, up to eight times unless `--max-steps` says otherwise, summing usage into one `tokens:` line; it writes `answer: …` and a terminal `status=<ok|max_steps|failed> steps=<n>` line on stdout, keeps a working turn's text when the cap stops it, and reports a provider failure as `failed`; a tool failure is a `tool_result` with `ok=false` that the model receives while the loop continues; `kennel ask --trace` writes step-grouped `[trace] step=N event=…` lines to stderr in place of the `[tool]` lines, so stdout stays answer-only; `kennel ask --output <schema.json>` adds a `final_answer` tool whose parameters are that schema, forces `tool_choice=required` on every request, returns an invalid payload to the model as the validation error (so it may retry) and prints the accepted payload's compact JSON as `answer: …`, with free text never ending such a run; `kennel ask --replay <file>` answers from a bare array of raw provider responses instead of a live provider, feeding each entry through the same response parser, so the real tools still run and the recorded run needs no key, no config and no network; `Tool::run` receives the run's `ExecutionContext` and `ToolRegistry::run(name, &ctx, args)` is the one dispatch path for both `ask` and `tool run`, so a local tool and an MCP proxy are called identically; `kennel tool schema calculator` prints the definition derived from the argument type, `kennel tool run calculator --args '<json>'` runs it without a provider call, and `kennel tools list` prints one aligned line per callable tool; `kennel mcp list --command '<cmd>'` speaks newline-delimited JSON-RPC 2.0 to a stdio MCP server, namespaces every tool as `mcp:<server>:<tool>` with the server's `inputSchema` unchanged, and prints them aligned, while `kennel ask --mcp '<cmd>'` registers those tools alongside the built-ins for the same bounded loop and `kennel tool run --mcp '<cmd>' --args '<json>' mcp:<server>:<tool>` calls one of them through the same registry (`--name` names the server); `kennel tool run http_fetch --args '{"url":"https://example.com"}'` fetches one https URL after blocking private, link-local and metadata addresses, with a redirect cap, a 1 MiB response cap and a 10 s timeout, and prints `status type N bytes`; `kennel tool run current_time --args '{"timezone":"Europe/Paris"}'` prints one RFC 3339 line carrying the zone's offset and name; `kennel context show <events.json>` folds a recorded event log and prints one summary line plus one line per event, with no provider call and no config. `kennel corpus add <dir|file> --name <kb>` ingests text, markdown, CSV, JSON and PDF into the SQLite state file, embeds every chunk through the provider's `/embeddings` and prints `<name>: <N> documents, <M> chunks (size=… overlap=…)`, with `--embedding-model <name>` pinning the model the corpus is stored with; `kennel corpus list` prints one aligned line per knowledge base and `kennel corpus remove <name>` cascades to its documents and chunks; `kennel search "<query>" --corpus <name> [--k N] [--min-score F] [--mode auto|keyword]` embeds the query with the corpus's stored model and prints one line per hit — `{:.2}` score, `document#ordinal` and a 160-character snippet — with `--k` defaulting to 5, `--min-score` to 0.35, and nothing at all when no chunk clears the threshold; the default `--mode auto` falls back to the keyword path when a vector-ready corpus has no hit, and `--mode keyword` ranks by term coverage alone with no provider. `kennel ask "<prompt>" --corpus <name>` attaches one knowledge base to the run as the `search_knowledge(query, k)` tool — absent from `kennel tools list`, because a run without `--corpus` cannot call it — and instructs the agent to cite the exact citations it returns, while a name the state file does not hold is one `error:` line and exit 1 before the first chat request and `--corpus` together with `--replay` is a usage error. Re-adding a document replaces its chunks and vectors instead of duplicating them, and the state file lives at `$KENNEL_STATE_DIR/state.sqlite3`, else `$XDG_DATA_HOME/kennel/state.sqlite3`, else `$HOME/.local/share/kennel/state.sqlite3`. T-v05-01 adds `src/memory.rs`: `Policy` (`off`, `sliding:N`, `compact`, `summarize`, `hierarchical:N`), the pure `build_request(context, policy)` that never changes the log, and `ContextOptimizer`, which runs as a `BeforeLlm` hook installed by `Agent::with_before_llm`. The hook sees the full request first and only swaps in the projection when the estimate clears `--context-threshold` / `KENNEL_CONTEXT_THRESHOLD` / `[context] threshold` (default 50 000; `0` always applies), calling the summarizer model from `--context-model` / `KENNEL_CONTEXT_MODEL` / `[context] model` (default the chat model) on a cache miss and caching the summary in `context.state`. Compaction replaces old tool results with per-tool references, sliding keeps the first user turn and the trailing window, and summarize and hierarchical replace the middle with one summary. Under `--trace` every request reports one `context:` line before its `provider.request` line. The previous tree — domain types, event schema, tool registry, the crate layout — was deleted on 2026-12-10 because it shipped before anything could run.
- **Order:** the order is the project's own. Each version is runnable on its own and depends only on the versions before it; no type, module or abstraction exists before the version that uses it. `docs/prd.md` §8 is the authority on order.
- **What this file is:** the work breakdown. `docs/prd.md` is *what* and *why*; `docs/architecture.md` is *how*; `docs/adr/` records decisions; this file is *what to build next, in what order, and how to prove it*.

---

## Rules

1. **Incremental order. No module before the version that uses it.** The version that introduces a concept owns it. If a task needs a type an earlier version has not introduced, the task is in the wrong version.
2. **Every task has a `Proof` and a `Mock`.** `Proof` is a runnable command with an observable result. `Mock` is a deterministic test that runs in CI, with no network and no API key. Neither may be "the build passes".
3. **A version ships only when its gate runs from a clean checkout**, using only documented steps. If the gate command does not run, the version is not tagged.
4. **One task = one PR.** A task that cannot be reviewed and proven on its own is split.
5. **No platform work before v0.8.** No platform database, HTTP server, dashboard, auth, budget, approval inbox or scheduler exists in v0.1–v0.7. Before v0.8 everything is a CLI binary. The single exception is a local SQLite file from v0.4 that holds the corpus, session and memory *state of the CLI*; it is not the platform store and carries no runs, agents or users. The platform store begins at v0.8.

## Verification levels

| Level | What it is | When it applies | Cost |
|---|---|---|---|
| **(a) Mock** | A deterministic test in `cargo test`. Recorded HTTP fixtures, a scripted provider, a fixture corpus. No network, no key. | Every task, always. It is what CI runs on every PR. | free |
| **(b) Proof** | The real binary against a real OpenAI-compatible provider, with the observed output pasted into the PR description. | Every task whose behavior involves a provider, a tool, or a model decision — which is most of them. | one API key, a few cents |
| **(c) Gate** | The version's own command, run from a clean checkout with only documented steps, immediately before tagging. | Once per version. | one configured key |

- **(b) needs a configured key and must never be committed.** `KENNEL_API_KEY` comes from the environment; `.env` is gitignored; `.env.example` carries names only. Traces, events, fixtures and PR text are redacted (T-v01-02 proves it). A proof that would print a key is a failed proof.
- **A task with no `Mock` is not mergeable**, even if its proof passed by hand. A proof cannot run in CI, so it proves the task once; the mock keeps it true.
- **A task with no `Proof` is not done**, even if the mock passes. The mock proves the code does what the test says; the proof shows the product does what the task says.
- The blocks below show the command and the output that must appear. T-v01-01 through T-v01-05, T-v03-02, T-v03-04, T-v03-05, T-v03-06, T-v03-07, T-v04-01 through T-v04-06 and T-v05-01 have been run; the T-v05-01 block is a replay run. For every other later block the output is still to be observed.

## Global definition of done

Every task, in addition to its own `Done` line:

- [ ] `cargo fmt --check` clean.
- [ ] `cargo clippy --all-targets -- -D warnings` clean.
- [ ] `cargo test` green, including the task's new mock test.
- [ ] The task's `Proof` output pasted into the PR description.
- [ ] No secret in any output, fixture, log, trace or PR text.
- [ ] `docs/` updated in the same PR — a changed command, flag, file or shape is a changed doc.

## Task IDs

IDs are `T-v<NN>-<TT>`: version, then a two-digit task number inside that version.

- `T-v01-01` is the first task of v0.1; `T-v10-04` is the last task of v1.0.
- The old `T-###` and `S-##` IDs are retired together with the deleted code. They are not reused and no doc points at them.

## Version map

The same table appears in `docs/prd.md` §8. Edit both together.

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

---

## v0.1 — First call

The first runnable artifact is an API call. This version builds the smallest thing that can be tested: a binary, a key, one request, one answer, one usage line. No tools, no loop, no trace types, no storage.

**Gate:** `kennel ask "What is 2 + 2?"` prints `4` and a `tokens:` line.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v01-01 | Binary skeleton and CI | S | — |
| T-v01-02 | Config and secret loading | S | T-v01-01 |
| T-v01-03 | One provider call with a recorded mock | M | T-v01-02 |
| T-v01-04 | `kennel ask` with usage in the output | S | T-v01-03 |
| T-v01-05 | The run's first trace line | S | T-v01-04 |

### T-v01-01 — Binary skeleton and CI

- **Reqs:** §6.5
- **Do:** `cargo new --bin kennel`; `--version` and `--help`; `rust-toolchain.toml`; `.github/workflows/ci.yml` running fmt, clippy (`-D warnings`) and test on every PR. No dependencies on a web framework, an ORM or a database.
- **Proof:**
  ```
  $ cargo run -q -- --version
  kennel 0.1.0
  $ cargo run -q -- --help
  Usage: kennel [OPTIONS]
  ```
- **Mock:** `tests/cli.rs` asserts `--version` exits 0 and stdout starts with `kennel `, and that `--help` exits 0 and mentions `Usage`.
- **Done:** both commands print the lines above on a fresh clone; CI runs the three gates on the PR; nothing else exists yet.

### T-v01-02 — Config and secret loading

- **Reqs:** FR-303, FR-305, §6.4
- **Do:** precedence flag > environment > `kennel.toml`; `KENNEL_API_KEY`, `KENNEL_BASE_URL` (default `https://api.openai.com/v1`), `KENNEL_MODEL`; `kennel config check` prints the resolved values with the key redacted; a missing key exits 2 before any network call; `.env` is gitignored and `.env.example` holds names only.
- **Proof:**
  ```
  $ kennel config check
  base_url  https://api.openai.com/v1
  model     gpt-4.1-mini
  embedding text-embedding-3-small
  api_key   set (redacted)
  source    KENNEL_API_KEY
  $ env -u KENNEL_API_KEY kennel config check; echo "exit=$?"
  error: KENNEL_API_KEY is not set
  exit=2
  ```
  Since T-v05-01 `kennel config check` also prints `context   <context_model>` and `threshold <n>` between the `embedding` and `api_key` lines — by default the chat model and `50000` — so the block above is the v0.1 output, not the current one.
- **Mock:** a precedence table test; a redaction test that runs the binary at `RUST_LOG=trace` and asserts the literal key never appears in stdout or stderr.
- **Done:** both outputs as above; the redaction test passes with a key that would otherwise be printed; no network call is made when the key is missing.

### T-v01-03 — One provider call with a recorded mock

- **Reqs:** FR-301, FR-302, FR-304
- **Do:** a `LlmClient` with one `chat` method; request `{model, messages}`; parse `choices[0].message.content` and `usage`; classify auth, rate-limit, context-length, malformed and network errors into distinct messages; `kennel provider check` sends one short prompt. Non-streaming only: FR-301's streaming clause has no consumer until the live trace at v0.8 (T-v08-05).
- **Proof:**
  ```
  $ kennel provider check
  model=deepseek-v4.1-flash status=ok prompt_tokens=37 completion_tokens=14 latency_ms=1224
  $ KENNEL_API_KEY=bogus kennel provider check; echo "exit=$?"
  error: authentication failed (401): {"error":{"type":"authentication_error","message":"Invalid credential"}}
  exit=1
  ```
- **Mock:** a stub HTTP server replaying `tests/fixtures/openai/chat_basic.json`; asserts the outgoing body has one user message; four error fixtures (401, 429, 400 context length, malformed JSON) map to four distinct messages.
- **Done:** the real call prints the line above; each error fixture produces its own message and exit code; no retry logic yet.

### T-v01-04 — `kennel ask` with usage in the output

- **Reqs:** FR-301, FR-302
- **Do:** `kennel ask "<prompt>"`, with `--model` and `--base-url` overrides; every non-flag argument is part of the prompt, so an unquoted prompt works too; prints the answer, then a usage line; exit 0 on success, 1 on a provider error with the classified message on stderr and no backtrace.
- **Proof:**
  ```
  $ kennel ask "What is the capital of France?"
  The capital of France is **Paris**.
  tokens: prompt=37 completion=19 total=56
  $ KENNEL_API_KEY=bogus kennel ask "hi"; echo "exit=$?"
  error: authentication failed (401): {"error":{"type":"authentication_error","message":"Invalid credential"}}
  exit=1
  ```
  The answer and token counts above are a recorded run and vary per call. What must hold: one answer line followed by one `tokens:` line whose counts equal the provider's `usage`; and on a provider error, one `error:` line on stderr, empty stdout, exit 1.
- **Mock:** `tests/ask.rs` against the stub server: stdout is the answer plus one `tokens:` line; the request hits `/chat/completions` with one `authorization` header and exactly one `user` message; `--model` and `--base-url` reach the request, before or after the prompt words; unquoted words join into one prompt; a trailing newline in the content is not doubled; a 401 fixture asserts exit 1, one `error:` line on stderr and empty stdout; an empty prompt and an unknown flag exit 2 with usage and make no request.
- **Done:** the real prompt answers and its `tokens:` line matches the provider's `usage`; a provider failure prints one line and exits 1.

### T-v01-05 — The run's first trace line

- **Reqs:** FR-202 (seed), FR-302, §6.4
- **Do:** `--trace` prints one numbered line per phase: `run.started`, `provider.request`, `provider.response`, `run.finished`; the sequence is contiguous; secrets are redacted; the trace goes to stderr so stdout stays answer-only. These are log lines, not typed events; the typed event log arrives at T-v03-01.
- **Proof:**
  ```
  $ kennel ask "What is 2 + 2?" --trace
  [trace] 1 run.started input="What is 2 + 2?"
  [trace] 2 provider.request model=gpt-4.1-mini messages=1
  [trace] 3 provider.response tokens=18/2 finish=stop
  [trace] 4 run.finished status=ok
  4
  tokens: prompt=18 completion=2 total=20
  ```
  The four lines above are the mock's values, recorded in `tests/fixtures/trace/ask_trace.golden`; a live answer and its token counts differ on every call.
- **Mock:** an exact golden file comparison; the trace prints no timestamp, so there is nothing to mask. Asserts the four line kinds appear in order with `seq` 1–4, and that a key in the environment never appears in the trace.
- **Done:** four ordered lines as above; golden file committed under `tests/fixtures/trace/`; stdout still parses as answer + usage with `--trace` on.

---

## v0.2 — Tools

The next step is action. This version lets the model ask for a tool, runs the tool, and returns its result. The loop here is deliberately the simplest one that can close the round trip; the formal `Agent` arrives in v0.3.

**Gate:** `kennel ask "What is 1234 * 5678? Use the calculator."` prints the `calculator` call, `7006652` and the answer.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v02-01 | Tool definition, schema and the calculator | M | T-v01-04 |
| T-v02-02 | Registry, allowlist and dispatch | S | T-v02-01 |
| T-v02-03 | Tool-call round trip in `kennel ask` | M | T-v02-02 |
| T-v02-04 | MCP client and namespaced tools | M | T-v02-02 |
| T-v02-05 | Network and time tools | M | T-v02-02 |

### T-v02-01 — Tool definition, schema and the calculator

- **Reqs:** FR-401, FR-402, FR-405
- **Do:** a `ToolDefinition` in the OpenAI wire shape `{"type":"function","function":{…}}`; argument structs derive their schema from Rust types; a `calculator` tool with a small expression parser (no `eval`, no shell); `kennel tool schema calculator` prints the definition and `kennel tool run calculator --args '<json>'` executes it.
- **Proof:**
  ```
  $ kennel tool schema calculator
  {"type":"function","function":{"name":"calculator","description":"Evaluate an arithmetic expression","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}
  $ kennel tool run calculator --args '{"expression":"1234*5678"}'
  7006652
  $ kennel tool run calculator --args '{"expression":"1/0"}'; echo "exit=$?"
  error: division by zero
  exit=1
  ```
- **Mock:** a schema snapshot test; a table of expressions including precedence and unicode digits; malformed arguments and a division by zero assert typed errors; a catch-unwind test asserts no panic.
- **Done:** the schema is derived from Rust, never hand-written; both commands as above; no panic path.

### T-v02-02 — Registry, allowlist and dispatch

- **Reqs:** FR-401, FR-404
- **Do:** a registry that looks tools up by name, rejects duplicate and empty names, and only exposes the tools an agent was given; an unknown or non-allowlisted name returns a typed error; `kennel tools list` prints the registry.
- **Proof:**
  ```
  $ kennel tools list
  calculator    Evaluate an arithmetic expression
  current_time  Current time in an IANA timezone
  delete_file   Delete a file under the file root (example tool: nothing is deleted)
  http_fetch    Fetch an https URL and report its status, content type and size
  list_files    List the entries of a directory under the file root
  read_file     Read a UTF-8 text file under the file root with line numbers
  unzip_file    Extract a zip archive under the file root
  $ kennel tool run unknown --args '{}'; echo "exit=$?"
  error: tool 'unknown' is not registered (available: calculator, current_time, delete_file, http_fetch, list_files, read_file, unzip_file)
  exit=1
  ```
  The listing grew to three tools at T-v02-05, to six at T-v04-05 and to seven at T-v04-06; the alignment and the typed unknown-name error are what this task proves.
- **Mock:** registry construction rejects duplicate and empty names; lookup of an unknown name is a typed error; a tool outside the passed allowlist is not resolvable even when it is registered globally.
- **Done:** both commands as above; one lookup path; nothing callable that the agent was not given.

### T-v02-03 — Tool-call round trip in `kennel ask`

- **Reqs:** FR-201 (first loop), FR-204
- **Do:** send tool definitions with the request; when the response carries a tool call, execute it, append a `tool` message keyed by `tool_call_id`, and call again; stop on a text answer; print the call and its result on stderr as `[tool]`.
- **Proof:**
  ```
  $ kennel ask "What is 1234 * 5678? Use the calculator."
  [tool] calculator {"expression":"1234*5678"} -> 7006652
  7006652
  tokens: prompt=214 completion=31 total=245
  ```
  The arguments, the answer's phrasing and the token counts above are a recorded run and vary per call; what must hold is one `[tool]` line per executed call, one `tokens:` line whose counts are the sum across every provider response in the run, and the answer on stdout.
- **Mock:** a scripted stub returns a tool call then an answer; asserts the second request contains the tool result keyed to the same id; a failing tool asserts the model receives the error string in the next request.
- **Done:** model asks, tool runs, result returns, model answers; the failure path is visible in the request.

### T-v02-04 — MCP client and namespaced tools

- **Reqs:** FR-403
- **Do:** an MCP client over stdio; tools listed at connect time and exposed as `mcp:<server>:<tool>`; the server's `inputSchema` passed through unmodified; per-call timeout; the server's process group killed and reaped; `kennel mcp list --command "<cmd>"` and `kennel ask --mcp "<cmd>"`. Stdio only; the HTTP transport is T-v08-09.
- **Proof:**
  ```
  $ kennel mcp list --command "python3 tests/fixtures/mcp/stub.py"
  mcp:stub:add   Add two numbers
  mcp:stub:echo  Echo the input
  $ kennel ask --mcp "python3 tests/fixtures/mcp/stub.py" "Add 2 and 3 with the add tool."
  2 + 3 = **5**
  tokens: prompt=958 completion=86 total=1044
  ```
  The listing is deterministic against the committed stub. The `ask` answer and token counts come from the configured provider and vary per call; the model chooses the tool. Any MCP server works — the stub keeps this proof reproducible.
- **Mock:** an in-repo stdio stub server exposes two tools; asserts listing, namespacing, a successful call, and that a dead command is a typed `server exited` error, not a crash; a test asserts the child is reaped, and it runs the command behind an environment-assignment prefix so the shell forks — the grandchild must die too, which only a process-group kill does on dash (Linux `/bin/sh`).
- **Done:** list and call as above; namespacing holds; a dead server is a tool error, not a crash; no zombie process.

### T-v02-05 — Network and time tools

- **Reqs:** FR-402
- **Do:** `http_fetch` with an https-only scheme allowlist, private/link-local/metadata address blocking, a redirect cap, a response-size cap and a timeout; `current_time` with an explicit IANA zone; both registered; every failure is a tool result.
- **Proof:**
  ```
  $ kennel tool run http_fetch --args '{"url":"https://example.com"}'
  200 text/html 528 bytes
  $ kennel tool run http_fetch --args '{"url":"http://169.254.169.254/latest/meta-data"}'
  error: blocked address 169.254.169.254 (link-local)
  ```
  The recorded byte count is whatever the site returned on the day; it is network-dependent, and what must hold is the shape `status type N bytes`.
- **Mock:** a table of blocked destinations (10/8, 172.16/12, 192.168/16, 127/8, 169.254/16, `::1`, the metadata hostname), a redirect to a private address, an oversized body and a timeout; the stub asserts no request was made to a blocked address; `current_time` renders a fixed clock in two zones.
- **Done:** both commands as above; every blocked case is a typed error before the socket; no panic.

---

## v0.3 — The ReAct agent

This version builds the loop's four components in dependency order: `ExecutionContext`, the tool abstraction, the LLM communication layer, then the `Agent`. The v0.2 loop is replaced, not extended sideways.

**Gate:** `kennel ask "<multi-step question>" --trace` prints at least three ordered steps and one final answer.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v03-01 | `ExecutionContext`, content items and the event log | M | T-v02-03 |
| T-v03-02 | One `Tool` trait for local and MCP tools | M | T-v03-01 |
| T-v03-03 | LLM communication layer (`LlmRequest`/`LlmResponse`) | M | T-v03-01 |
| T-v03-04 | `Agent` with `run`/`step`/`think`/`act` | L | T-v03-02, T-v03-03 |
| T-v03-05 | Trace, max steps, error-as-observation | M | T-v03-04 |
| T-v03-06 | Structured output through `final_answer` | M | T-v03-04 |
| T-v03-07 | Multi-step golden run | M | T-v03-05 |

### T-v03-01 — `ExecutionContext`, content items and the event log

- **Reqs:** FR-201, FR-202
- **Do:** `Message`, `ToolCall`, `ToolResult` content items; `Event { id, run_id, seq, author, at, content }`; `ExecutionContext { events, current_step, state, final_result }`; append assigns a contiguous `seq`; a recorded log can be folded back into a context; `kennel context show <events.json>` prints the fold.
- **Proof:**
  ```
  $ kennel context show tests/fixtures/multi_step.events.json
  run=01J9Z6K3 events=7 step=3 final="49"
  1 user      message
  2 agent     tool_call calculator {"expression":"6*7"}
  ...
  ```
- **Mock:** serde round trip for each content item; a fold test asserting step count, state and final result; append test asserting `seq` 1..N with no gaps.
- **Done:** the fixture folds as shown; `seq` contiguous; an appended event cannot be mutated afterwards.

### T-v03-02 — One `Tool` trait for local and MCP tools

- **Reqs:** FR-401
- **Do:** one `Tool` trait whose execute receives the execution context; local tools and MCP tools both implement it; one registry and one lookup path; the agent does not know which kind a tool is.
- **Proof:**
  ```
  $ kennel tool run calculator --args '{"expression":"2+2"}'
  4
  $ kennel tool run --mcp "python3 tests/fixtures/mcp/stub.py" --args '{"a":2,"b":3}' mcp:stub:add
  5
  ```
  The stub is the reproducible server. A bare `mcp:<server>:<tool>` name carries no command to spawn, and `@modelcontextprotocol/server-everything` has no `add` tool (its addition tool is `get-sum`), so the MCP line names `--mcp`. Any stdio MCP server works; `--name` names it when the derived name would collide.
- **Mock:** a test tool asserts it receives the run id and a seeded state key; the MCP adapter passes the same context; a test asserts both resolve through the same registry call; `kennel tool run --mcp …` calls the stub's `add` and prints `5`, and a `--mcp` with no value exits 2.
- **Done:** both commands use one path; context reaches tools; no second dispatch mechanism exists.

### T-v03-03 — LLM communication layer

- **Reqs:** FR-301, FR-302, FR-304
- **Do:** `LlmRequest { instructions, contents, tools, tool_choice }`; `LlmResponse { content, usage, finish_reason, error }`; the adapter builds OpenAI messages — assistant text and its tool calls in one message, `tool` role for results — and parses back; `kennel provider check --echo-request` prints the wire body without sending; a provider failure is a value in `LlmResponse`, not a panic.
- **Proof:**
  ```
  $ kennel provider check --echo-request
  {"model":"gpt-4.1-mini","messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"ping"}],"tools":[]}
  $ kennel provider check
  model=gpt-4.1-mini status=ok prompt_tokens=14 completion_tokens=1
  ```
- **Mock:** golden wire-format tests for assistant text, assistant plus two tool calls, and two tool results; response fixtures parse to the same `LlmResponse`; an error fixture returns `error` with no content; a call whose arguments are not valid JSON keeps its raw string, is echoed back in the assistant `tool_calls`, and receives an error `ToolResult` (`invalid arguments: …`) without the tool being invoked.
- **Done:** the echoed body matches the golden file; parse round trip holds; `error` never panics the caller.

### T-v03-04 — `Agent` with `run`/`step`/`think`/`act`

- **Reqs:** FR-201, FR-203
- **Do:** `Agent { name, instructions, model, tools, max_steps }`; `run` appends the user event and loops `step` until a final answer or the step cap; `step` = prepare request → think → append the response event → act → append the result event → increment. The loop moves out of the CLI into this type; **the CLI output does not change in this task** — the step-grouped trace and status lines are T-v03-05.
- **Proof:**
  ```
  $ kennel ask "What is 1234 * 5678? Use the calculator."
  [tool] calculator {"expression":"1234 * 5678"} -> 7006652
  1234 × 5678 = **7,006,652**
  tokens: prompt=867 completion=59 total=926
  ```
  The answer and token counts are a recorded run and vary per call; what must hold is that `kennel ask` produces exactly the output it produced before this task — same `[tool]` line, answer and `tokens:` line.
- **Mock:** a scripted provider drives `Agent::run` directly: a one-step text answer and a two-step tool-then-answer both produce the expected event sequence (user, agent response, agent tool result), step count, final output and summed usage; a `max_steps` fixture whose provider always asks for a tool stops at the cap and returns partial output instead of looping.
- **Done:** `run` returns output plus context; both goldens match; no path loops without the step cap; the CLI's observable output is unchanged.

### T-v03-05 — Trace, max steps, error-as-observation

- **Reqs:** FR-202, FR-203, FR-204
- **Do:** `ask` now prints the step-grouped trace (`[trace] step=N event=…`) on stderr, `answer: …` and a terminal `status=<ok|max_steps|failed> steps=<n>` on stdout (with the summed `tokens:` line when a call succeeded), replacing the per-phase `[trace] 1 run.started …` lines; `--max-steps <n>` overrides the eight-call cap; the cap ends with status `max_steps` and keeps the last working turn's text as partial output; a tool failure becomes a `tool_result` with `ok=false` and the loop continues; a provider failure after retries ends with `failed`. Since T-v05-01 every request also prints its `context: strategy=… applied=… kept=… dropped=… tokens_est=… threshold=…` line and a `[trace] step=N event=provider.request messages=N` line immediately before the call; both are stderr-only and appear only under `--trace`.
- **Proof:**
  ```
  $ kennel ask "Search for it" --mcp "flaky-mcp" --trace
  [trace] step=1 event=tool.call tool=mcp:flaky:search
  [trace] step=1 event=tool.result ok=false error="server exited during call"
  [trace] step=2 event=provider.response final=true
  answer: I could not search; here is what I know…
  status=ok steps=2
  $ kennel ask "…" --max-steps 1 --trace
  status=max_steps steps=1
  ```
  The summed `tokens: prompt=… completion=… total=…` line stays between `answer:` and `status=` whenever a call succeeded; its counts vary per call. A `tool.call` line also carries `args=<json>` (or the preserved raw string when the arguments did not parse). The lines above were recorded at T-v03-05; a current binary also prints the `context:` line and the `provider.request` line for every request.
- **Mock:** fixtures for tool-error-then-recovery, step-cap, and provider-error; asserts distinct terminal statuses.
- **Done:** three observable outcomes with three distinct statuses; the error text reaches the model in the next request.

### T-v03-06 — Structured output through `final_answer`

- **Reqs:** FR-206
- **Do:** `--output <schema.json>` injects a `final_answer` tool, sets `tool_choice=required`, terminates only on its successful call, validates the payload and returns JSON; free text is not accepted as final when a schema is set. The schema file is read and compiled once before the provider is contacted, so an unreadable, unparsable or uncompilable schema exits 2 without a request.
- **Proof:**
  ```
  $ kennel ask "Sentiment of: I love this" --output tests/fixtures/sentiment.schema.json
  [tool] final_answer {"sentiment":"positive","confidence":0.97} -> {"sentiment":"positive","confidence":0.97}
  answer: {"sentiment":"positive","confidence":0.97}
  tokens: prompt=491 completion=100 total=591
  status=ok steps=1
  ```
  The JSON and the token counts are a recorded run and vary per call; what must hold is that the `[tool] final_answer … -> …` line carries both the call's arguments and the validated result, that `answer:` carries the accepted payload's compact JSON, and that the summed `tokens:` line sits between it and `status=ok steps=<n>`.
- **Mock:** fixtures for validation-then-retry (a payload the schema rejects comes back as an `error:` observation and the model retries), free-text-not-final under a schema (the cap stops the run and keeps the text as partial output) and the CLI `--output` run (a missing file or an uncompilable schema exits 2 with no request); the request assertions pin `tool_choice=required` and the `final_answer` definition, and a unit test pins that definition's parameters to the schema verbatim.
- **Done:** typed JSON out; invalid payload retried with the error as observation; free text rejected when a schema is configured.

### T-v03-07 — Multi-step golden run

- **Reqs:** FR-201, FR-203, FR-204
- **Do:** `tests/fixtures/multi_step.json` is a bare JSON array of raw OpenAI wire responses, one per provider call: calculator `6*7`, calculator `42+7`, then the text answer. `--replay <file>` feeds each entry through the same response parser a live call uses, so the real calculator executes and every result is derived, not read from disk; `--output` and `--mcp` keep working with it. Replay skips config resolution entirely — no `KENNEL_API_KEY`, `KENNEL_BASE_URL` or `KENNEL_MODEL`, no `LlmClient`, no network — and `--model`/`--base-url` are accepted but ignored; the fixture is loaded and validated first, so a read, parse or validation failure is one `error:` line and exit 2. The stderr trace is committed as `tests/fixtures/trace/multi_step.golden`; stdout is asserted in the test.
- **Proof:**
  ```
  $ kennel ask "What is 6 times 7, then add the number of days in a week?" --replay tests/fixtures/multi_step.json --trace
  [trace] step=1 event=tool.call tool=calculator args={"expression":"6*7"}
  [trace] step=1 event=tool.result ok=true output="42"
  [trace] step=2 event=tool.call tool=calculator args={"expression":"42+7"}
  [trace] step=2 event=tool.result ok=true output="49"
  [trace] step=3 event=provider.response final=true
  answer: 49
  tokens: prompt=360 completion=50 total=410
  status=ok steps=3
  ```
  The run is deterministic: the fixture fixes every provider response, so repeated runs are byte-identical.
- **Mock:** the golden trace is compared byte for byte against `tests/fixtures/trace/multi_step.golden`, with the stdout answer, summed usage and step count asserted separately; the same run is executed twice and both stdout and stderr must be byte-identical; a missing fixture exits 2 with one `error: cannot read` line, empty stdout and no request to a mockito server that expects zero, and no key is set, which pins the no-network/no-key property. Unit tests in `src/replay.rs` cover exhaustion without a panic and a malformed entry failing at load.
- **Done:** golden test in CI; identical output on repeated runs; no network.

---

## v0.4 — Knowledge

The loop's first extension: internal data, search, and the filesystem. This version also introduces the **first durable state** — a local SQLite file for the corpus index. It is CLI state, not the platform store, and holds no runs, agents or users.

**Gate:** `kennel corpus add tests/fixtures/corpus --name demo` then `kennel ask "<question from the corpus>" --corpus demo` prints an answer citing `file#chunk`.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v04-01 | Corpus ingest and chunking | M | T-v03-04 |
| T-v04-02 | Embeddings and vector search | M | T-v04-01 |
| T-v04-03 | Keyword fallback | S | T-v04-02 |
| T-v04-04 | `search_knowledge` with citations | M | T-v04-02, T-v04-03 |
| T-v04-05 | Structure-based file tools | M | T-v03-02 |
| T-v04-06 | Tool callbacks and approval | M | T-v03-04 |

### T-v04-01 — Corpus ingest and chunking

- **Reqs:** FR-701, FR-702, FR-705
- **Do:** `kennel corpus add <dir|file> --name <kb> [--size <chars>] [--overlap <chars>]` reads `.txt`, `.md`/`.markdown`, `.csv` and `.json` as UTF-8 and `.pdf` through `pdf-extract` (ADR 0005), splits each document into fixed windows measured in Unicode scalar values (defaults 800 and 100; `--size` must be greater than zero and `--overlap` smaller than the size, else usage error), and stores the chunks in the local state file: `$KENNEL_STATE_DIR/state.sqlite3`, else `$XDG_DATA_HOME/kennel/state.sqlite3`, else `$HOME/.local/share/kennel/state.sqlite3`. `KENNEL_STATE_DIR` names the directory, not the file; it is created on demand and every open sets WAL, `synchronous=NORMAL`, a busy timeout and `foreign_keys=ON` (ADR 0003). A file is one document stored under its basename; a directory is walked recursively in sorted order, unsupported files are skipped and symlinked directories are not followed, and each document is stored under its path relative to the corpus root, so later citations are `moon.md#2`. Re-adding a document keeps its row, deletes its chunks and inserts the new ones — ids change, the count does not grow — and re-adding a knowledge base points it at the new root without pruning documents absent from a re-scan. `corpus list` prints one aligned line per knowledge base, sorted by name, and nothing at all for an empty state; `corpus remove <name>` cascades to documents and chunks and prints `removed <name> (<N> documents, <M> chunks)`, while a name that is not there is an error. Runtime failures — unreadable path, unsupported single file, non-UTF-8 text, a PDF with no text layer, a state-file failure — are one `error:` line on stderr and exit 1; a bad flag or an unknown subcommand exits 2 with the usage line. The PDF extractor choice is recorded in ADR 0005 as a measured fact, not assumed; ingest is all-or-nothing and has no per-file byte cap at v0.4 (ADR 0005).
- **Proof:**
  ```
  $ kennel corpus add tests/fixtures/corpus --name demo
  demo: 3 documents, 41 chunks (size=800 overlap=100)
  $ kennel corpus list
  demo  tests/fixtures/corpus  3 documents  41 chunks
  ```
  The three fixture documents chunk as `moon.md` 2, `planets.csv` 20 and `stars.json` 19 at the defaults, which is the 41 above; `moon.md#1` holds `The Moon orbits Earth at an average distance of…` and `moon.md#2` holds `The Moon's perigee (closest approach) is 356,500 km`, the two sentences later proofs cite.
- **Mock:** unit tests in `src/rag/chunk.rs` pin the unicode/emoji window boundaries, empty text, the exact-multiple advance and the overlap between consecutive chunks, plus size/overlap validation and a struct literal whose overlap exceeds the window (the step stays one character, so chunking terminates instead of underflowing); `src/state.rs` pins the directory precedence; `src/main.rs` unit tests pin `render_listings` alignment for document counts of differing digit widths and multi-byte names/roots, and its empty-slice output; `tests/corpus.rs` asserts the fixture proof line and the aligned list line, a valid custom `--size 100 --overlap 20` ingest of `moon.md` reporting 16 chunks, the cited sentence in each `moon.md` chunk, re-ingest with the same 41 rows and every chunk id replaced, `corpus remove` cascading to an empty list, `corpus remove ghost` against an untouched state directory exiting 1 with `error: knowledge base 'ghost' does not exist` and creating no state file, a knowledge-base re-add that adds a document outside the directory alongside its documents and keeps it (plus its chunks) through a re-scan, with the root overwritten and `created_at` preserved, each supported text format as one document, an empty file as one document with no chunks, an unsupported file / missing path / non-UTF-8 file / scanned PDF / unusable state directory as named errors, `text.pdf` keeping its sentence, two state directories isolated, a recursive walk that reads a symlinked file and does not enter a symlinked directory, and nine usage shapes (including `corpus remove ""`) exiting 2 without writing state. Since T-v04-02 ingest embeds, every child is pointed at one process-wide stub `/embeddings` endpoint (ADR 0006); none of the counts or assertions above change with it.
- **Done:** counts as above; re-ingest does not duplicate and replaces chunk ids; a PDF with a text layer extracts and a scanned one fails with a named error; `corpus list` and `corpus remove` run offline with no key, while `corpus add` needs the provider from T-v04-02 because it embeds every chunk (ADR 0006).

### T-v04-02 — Embeddings and vector search

- **Reqs:** FR-702, FR-703
- **Do:** `corpus add` embeds every chunk through `POST {base_url}/embeddings` before its one write transaction, in batches of 64 inputs (`Embedder`, ADR 0006), and stores each vector as a little-endian `f32` blob on the chunk. The knowledge base records `embedding_model` and `dimensions`, and one model wins: an existing corpus whose stored model differs from the caller's is refused with both values and the `corpus remove` way out, before any embedding call. The stored vector length can only be measured once the provider has answered, so a corpus whose stored `dimensions` differ from the vectors this model produces is refused inside the write transaction, before any row is written, leaving the corpus and every stored row as they were at the cost of one wasted embedding run. The model is resolved like every other config field — `--embedding-model` (only `corpus add` has it), `KENNEL_EMBEDDING_MODEL`, `[provider] embedding_model`, else `text-embedding-3-small` — and `corpus add` and `search` resolve only those three provider fields (base URL, key, embedding model), so no chat model (`KENNEL_MODEL`) is required for either. `kennel search "<query>" --corpus <name> [--k N] [--min-score F]` takes the query as every non-flag word, embeds it with the corpus's stored model, and ranks the corpus by cosine computed in Rust: `k` defaults to 5, `min-score` to 0.35, a chunk below the threshold is dropped, and the sort is score descending then document path ascending then ordinal ascending, so ties are reproducible. The query is embedded with the stored model, so the config's default only matters for a corpus that has none. A chunk with `NULL` embedding, or one whose vector length differs from the query's, is skipped rather than scored; a corpus ingested before this task has a `NULL` model and answers no hits without a network call in the default mode — `--mode keyword` still queries it offline — and re-running `corpus add` is what embeds it (no lazy backfill during search). Each hit prints `{:.2}` score, two spaces, `document#ordinal` padded to the widest citation in characters, two spaces, then a snippet of at most 160 characters with whitespace collapsed to single spaces and `…` in the last position when cut; no hits from the vector path print nothing and exit 0 unless the keyword fallback of T-v04-03 finds a term. A missing corpus is the `corpus remove` error, answered before any config is resolved so it needs no key, and it creates no state file; a corpus whose model is `NULL` answers no hits the same way in the default mode (keyword mode can query it offline) — no config, no key, no network call — and so does one that has a model but no chunk carrying a vector; a blank `--corpus` value, an unknown flag, a bad `--k` or a bad `--min-score` is a usage error; only a corpus with a model and at least one vector resolves the config, and a missing key there exits 2. State files written by v0.4-01 are migrated in place on open — nullable `ALTER TABLE ADD COLUMN` for `chunks.embedding`, `knowledge_bases.embedding_model` and `knowledge_bases.dimensions`, detected from `PRAGMA table_info`, idempotent, no refusal and no data loss. `corpus list` and `corpus remove` stay offline.
- **Proof:**
  ```
  $ kennel corpus add tests/fixtures/corpus --name demo
  demo: 3 documents, 41 chunks (size=800 overlap=100)
  $ kennel search "Moon perigee distance" --corpus demo
  0.58  moon.md#2      daylight to minus 170 at night. Ice survives only in permanently shadowed craters near the poles, where it was confirmed by the LCROSS impact in 2009 and by a…
  0.50  planets.csv#7  0,0.125,2011,receives about the same light as Earth Gliese 581 g,exoplanet,Gliese 581,10700,36.562,0.146,2010,disputed habitable zone candidate Barnard's Star …
  0.46  planets.csv#2  ound by mathematical prediction Moon,moon,Earth,1737.4,27.322,0.00257,prehistoric,tidally locked to Earth Phobos,moon,Mars,11.3,0.319,0.00006,1877,spiralling s…
  0.45  planets.csv#9  chaotically rotating Kerberos,moon,Pluto,9.5,32.168,0.00038,2011,discovered by Hubble Styx,moon,Pluto,8.0,20.161,0.00028,2012,smallest known Plutonian moon Dys…
  0.45  moon.md#1      # The Moon The Moon orbits Earth at an average distance of 384,400 km, completing one sidereal revolution every 27.3 days. Its surface is covered in regolith, …
  $ kennel search "Moon perigee distance" --corpus demo --k 1
  0.58  moon.md#2  daylight to minus 170 at night. Ice survives only in permanently shadowed craters near the poles, where it was confirmed by the LCROSS impact in 2009 and by a…
  $ kennel search "Moon perigee distance" --corpus demo --min-score 0.5
  0.58  moon.md#2  daylight to minus 170 at night. Ice survives only in permanently shadowed craters near the poles, where it was confirmed by the LCROSS impact in 2009 and by a…
  $ kennel search "sourdough starter hydration" --corpus demo; echo "exit=$?"
  exit=0
  $ kennel search "moon" --corpus ghost; echo "exit=$?"
  error: knowledge base 'ghost' does not exist
  exit=1
  ```
  The five lines, their scores and their snippets are a recorded live run of the shipped binary on 2026-12-12 against the configured gateway with `text-embedding-3-small` (1536 dimensions, 6144-byte blobs; ADR 0006), and they vary with the model and the corpus. `moon.md#2` is the chunk that holds the perigee sentence — the chunk starts earlier, which is why the snippet does not show it — and `moon.md#1` is the chunk that holds the distance sentence. What must hold: one line per hit with the score, the padded `document#ordinal` and the snippet; a smaller `--k` or a higher `--min-score` only removes lines; an unrelated query prints nothing and exits 0; a missing corpus is one `error:` line and exit 1.
- **Mock:** `tests/search.rs` points the binary at a stub `/embeddings` endpoint whose vectors are a function of the input text and asserts the exact ranked output for three known chunks (0.99 then 0.80, citations padded, snippet whole), the `--min-score 0.9` cut, the `--k 1` cut, an unrelated query printing nothing with exit 0, a missing corpus exiting 1 with `error: knowledge base 'ghost' does not exist` and creating no state file, that same answer with no key, no base URL and no model in the environment, a v0.4-01-shaped corpus answering nothing with no key while a stub endpoint records zero requests, the exact stdout format, the 64-input cap (one 650-character document chunked into 65 pieces makes two requests, `64` then `1`), eight usage shapes (including `--corpus ""`) exiting 2 without writing state, a mismatched `--embedding-model` naming both models and re-adding with the stored one succeeding, and a search whose request body names the corpus's stored model rather than the configured default, plus `KENNEL_EMBEDDING_MODEL` naming a new corpus's model when the flag is absent (a later `--embedding-model` is then refused for differing from it), a run with `KENNEL_MODEL` absent from the environment that ingests and then searches a corpus, so the chat model is proven unnecessary, two tied documents and one two-chunk document printing `alpha.md#1`, `zeta.md#1`, `zeta.md#2` in that order, and a second ingest whose vectors change from 3 to 5 dimensions exiting 1 with one `error:` line naming both lengths while the stored `dimensions` and chunk rows are unchanged, a corpus with a model but no chunk answering nothing with no key while a stub endpoint records zero requests, and a hand-shortened stored vector being skipped so the query still exits 0 with only the other hit. `tests/corpus.rs` writes a v0.4-01-shaped database itself (the old schema, one document, one chunk), opens it, and asserts the three columns exist, the old chunk and its text survive with a `NULL` vector, and `search` over it returns no hits instead of erroring; it also pins that `corpus add` of a path that cannot be read exits 1 without creating a state file. Unit tests: `src/rag/embed.rs` pins the batch split (`64` then `1` for 65 inputs), the empty-input case making no request, `index`-order restoration from an out-of-order response, malformed JSON, a missing vector, an empty vector, a repeated index named as a duplicate rather than as a missing input, and a ragged response whose second vector is shorter as named errors (the ragged one naming the index and both lengths), a non-2xx status without key material, an unreachable host, `with_model` retargeting, and the trailing-slash trim; `src/rag/search.rs` pins cosine (identical, orthogonal, opposite, zero vector, mismatched length skipped), the snippet (whitespace collapse, the 160-character cut with `…`, a multi-byte cut on a boundary), the rank comparator (equal scores falling to document path and then ordinal, each key load-bearing on its own) and the bounded top-`k` selection matching the naive sort-and-truncate for every `k`, ties included, and the readiness decision (an unknown name is missing, a corpus with no model is idle, a model with no chunk or only `NULL` vectors is idle, a model with an embedded chunk is ready with the stored model); `src/rag.rs` pins the ingest pin itself (a missing base adopts the caller's length, a matching model and length keep the stored length, a different model or length is refused, an unmeasured add keeps the stored length, a legacy row adopts the caller, a model mismatch wins over a length mismatch); `src/text.rs` pins the shared cap (whitespace collapse, exactly the cap returned whole, one character over cut with `…` last, a multi-byte cut on a boundary), the credential scrub (a `Bearer` run, an `sk-` key body, a long identifier-shaped token, a plain sentence left alone, a word that only starts with `Bearer` left whole, and a `Bearer` followed by an ordinary word still read as a header) and the shared error summary (a multi-line body collapsed to one line, a body over the cap cut with `…`, an empty or whitespace-only body reported as none, a key scrubbed) and the bounded error-body read (exactly the 1 MiB cap read whole, one byte over keeps only the cap, invalid UTF-8 decoded lossily); `src/rag/store.rs` pins the migration against the v0.4-01 schema, its idempotency over repeated calls, and the vector blob round trip including a partial tail; `src/main.rs` pins `render_hits` alignment (differing citation widths, multi-byte names, an already-truncated snippet, the empty slice).
- **Done:** a real corpus ranks as recorded above and an unrelated query returns nothing; ranking against the stub is deterministic and asserted line for line; batching is capped at 64 inputs and documented in ADR 0006; an old state file opens, keeps its rows and answers no hits until it is added again; `corpus add` needs the provider, `corpus list` and `corpus remove` do not.

### T-v04-03 — Keyword fallback

- **Reqs:** FR-703
- **Do:** `kennel search "<query>" --corpus <name> [--k N] [--min-score F] --mode auto|keyword`, default `auto`: the cosine path plus the keyword fallback, which fires when — and only when — the corpus is vector-ready and produced no hit at or above `--min-score`. Idle and legacy corpora keep T-v04-02's answer: no hits, exit 0, no key and no request, because the fallback is for a near miss and does not change what an unembedded corpus means. `--mode keyword` is the keyword path alone, fully offline, and works on any existing corpus, including one ingested before embeddings existed. The index is built in memory per query from the stored chunk text — an inverted index over the query's distinct terms — so there is no postings table, no schema change and no ingest change; SQLite FTS5 replaces it at v0.8 with the same query contract (the FTS note above). `rag::keyword::tokenize` splits on every non-alphanumeric Unicode character and lowercases each token, keeping digits and using no stop-word list. A chunk's score is the number of distinct query terms it holds divided by the number of distinct query terms, in `0.0..=1.0`, so repeated query words collapse; `--k` (default 5) and `--min-score` (default 0.35) cut exactly as on the vector path, ties fall to the same comparator (score descending, then document path, then ordinal), and a query that tokenizes to no term, an empty corpus or `k == 0` is no hits and exit 0. A keyword snippet is match-centred: it starts at the sentence holding the first matched token (back to just after `. `, `! `, `? ` or a newline) and is capped at the same 160 characters with whitespace collapsed and `…` last; when that sentence start would push the match outside the window, it starts at a word boundary up to 60 characters before the match instead, so the matched term is always visible. The vector path keeps its chunk-start snippet. Both modes render through the same `render_hits`, and the exit-code policy is unchanged.
- **Proof:**
  ```
  $ kennel corpus add tests/fixtures/corpus --name demo
  demo: 3 documents, 41 chunks (size=800 overlap=100)
  $ kennel search "perigee" --corpus demo --mode keyword
  1.00  moon.md#2  The Moon's perigee (closest approach) is 356,500 km and its apogee (farthest point) is 406,700 km. A perigee that coincides with a full moon produces a supermo…
  ```
  The line is a recorded live run of the shipped binary on 2026-12-13 against the configured gateway with `text-embedding-3-small`, with the corpus ingested just above and a throwaway `KENNEL_STATE_DIR`; the ingest needs the provider, the keyword search does not. What must hold: the score is `1.00` because the query is one distinct term and the chunk holds it; the citation is the chunk that holds the perigee sentence; the snippet starts at that sentence rather than at the chunk's first sentence, and its last character is `…` at the shared 160-character cap. Re-running the `search` with `KENNEL_API_KEY` and `KENNEL_BASE_URL` unset prints the same line, which is what proves no request is made.
- **Mock:** `tests/search.rs` ingests the three-document stub corpus and asserts `keyword_mode_prints_the_matching_chunk_without_an_embedding_request` prints `1.00  perigee.txt#1  The Moon's perigee is 356,500 km.` while a stub `/embeddings` records zero requests for the query; `keyword_mode_needs_no_provider_and_queries_a_legacy_corpus` queries a v0.4-01-shaped state file (the `before` chunk) with no key, no base URL and no model while a stub records zero requests; `auto_falls_back_to_keywords_when_no_vector_clears_the_threshold` uses a vector function that makes the `Earth` query orthogonal to every stored vector and asserts the keyword hit prints; `auto_does_not_fall_back_when_a_vector_hit_exists` pins the two cosine lines for a query that only one chunk holds as a word; `keyword_mode_applies_k_and_min_score` asserts the half-covered lines, the `--k 1` cut and the `--min-score 0.6` cut; `a_missing_corpus_in_keyword_mode_is_the_same_error` pins the one-line error, exit 1 and no state file; `usage_errors_exit_2_with_the_usage_line` gained `--mode vector`, `--mode ""`, a missing `--mode` value and `--corpus ""` with a mode. The existing idle and legacy auto tests still print nothing with zero requests. Unit tests in `src/rag/keyword.rs`: `tokenizing_lowercases_and_drops_punctuation`, `tokenizing_keeps_digits_and_folds_unicode_case`, `a_repeated_query_word_is_one_term` and `a_punctuation_only_text_has_no_tokens` pin the tokenizer; `the_score_is_the_share_of_distinct_query_terms_found` pins 1 of 1, 1 of 2 and 2 of 2; `a_higher_threshold_drops_partial_matches`, `k_truncates_the_ranked_hits` and `equal_scores_rank_by_document_path_then_ordinal` pin the shared cuts and tie order; `a_query_with_no_tokens_has_no_hits`, `an_empty_corpus_has_no_hits`, `a_zero_k_reads_no_chunk` and `an_unknown_knowledge_base_is_missing` pin the empty answers; `a_snippet_starts_at_the_sentence_that_holds_the_match`, `a_newline_starts_the_sentence`, `a_long_sentence_falls_back_to_a_word_boundary_before_the_match`, `a_snippet_collapses_whitespace`, `a_long_snippet_is_capped_and_ends_with_an_ellipsis`, `a_multibyte_text_is_sliced_on_a_character_boundary`, `a_match_at_the_chunk_start_starts_the_snippet_there` and `a_text_without_a_wanted_term_falls_back_to_the_chunk_start` pin `match_snippet`.
- **Done:** keyword mode answers offline on any corpus, including a legacy one; auto falls back only for a vector-ready corpus with no vector hit; both modes share `--k`, `--min-score`, the comparator and the output; the FTS5 swap at v0.8 keeps these tests.

### T-v04-04 — `search_knowledge` with citations

- **Reqs:** FR-704
- **Do:** `kennel ask "<prompt>" --corpus <name>` attaches one knowledge base to the run. `search_knowledge(query, k)` is registered for that run alone — it holds the state connection, the embedder and the corpus name — so `kennel tools list` does not show it and a run without `--corpus` cannot call it; its schema is derived from the argument struct through the same `tool_definition` every built-in uses (`query` required, `k` optional, absent meaning `rag::DEFAULT_K` and `0` meaning no hits), never hand-written JSON. Retrieval is `rag::search::search_ready`, which holds the readiness→cosine→keyword rule: `rag::search::search_auto` asks readiness and delegates to it, and `kennel search`'s auto mode asks readiness itself — so config is resolved only for a ready corpus — and then calls the same `search_ready`, while an idle or legacy corpus (no model, no vectors) still answers no hits and makes no request instead of becoming a keyword answer. The result is one line per hit, `<document>#<ordinal>: <snippet>`, joined with newlines, or exactly `no hits`; every citation is a stored hit's document and ordinal, so nothing in the text can be invented. Each hit's line carries evidence rather than the ranked snippet: the tool reads the whole stored chunk back and re-snippets it around the longest query term the chunk holds (ties keep query order, so a stop word like `the` cannot win the anchor), so the window shows the matched term instead of the chunk's opening characters; a chunk holding no query term, or a citation the state file no longer holds, keeps the ranked snippet, and `kennel search`'s own vector snippet policy is unchanged. A blank `query`, a missing `query` or arguments that are not that object are `ToolError::InvalidArguments`; a retrieval failure is the tool result the model reads, not a crash. A blank `--corpus` value or a missing one is a usage error, and `--corpus` with `--replay` is refused because replay resolves no config, needs no key and makes no request by contract. A name the state file does not hold is `error: knowledge base '<name>' does not exist` and exit 1, answered from the state file before the first chat request and without creating a state file; an idle corpus registers the tool like a ready one, and both build the embedder from the run's `--base-url` override so the flag reaches `/embeddings` as well as `/chat/completions`. With a corpus attached the agent receives one instruction: use the tool, cite the exact citations it returns in square brackets (`[document#2]`), and never cite a source it did not return. Enforcement is that instruction plus the mocks below — there is no post-run check that fails an uncited answer.
- **Proof:**
  ```
  $ kennel corpus add tests/fixtures/corpus --name demo
  demo: 3 documents, 41 chunks (size=800 overlap=100)
  $ kennel ask "How far is the Moon at perigee?" --corpus demo
  answer: At perigee — the Moon's closest approach to Earth — it is about **356,500 km** away [moon.md#2].

  For context, the orbit is elliptical rather than circular, so the distance varies by roughly 50,000 km over the month: apogee (farthest point) is about 406,700 km, and the average distance is 384,400 km [moon.md#2][moon.md#1]. When perigee coincides with a full moon, the result is a "supermoon" [moon.md#2].
  tokens: prompt=3509 completion=317 total=3826
  status=ok steps=3
  ```
  This is one live run of the shipped binary on 2026-12-13 against the configured gateway with a throwaway `KENNEL_STATE_DIR`; the ingest needs the provider because it embeds, and the ask needs it for chat and for the query embedding. The answer, the token counts and the queries the model chooses vary per call — this run made three `search_knowledge` calls, and the last line it read for `moon.md#2` was `moon.md#2: The Moon's perigee (closest approach) is 356,500 km and its apogee (farthest point) is 406,700 km. A perigee that coincides with a full moon produces a supermo…`. What must hold: exit 0; the answer states the perigee figure and carries a bracketed `[moon.md#2]` citation; the tool's `moon.md#2` line carries that sentence rather than the chunk's opening paragraph, so the figure is in the evidence the model read; the citation resolves to the stored chunk `moon.md` ordinal 2; every other citation the answer prints names a chunk the same tool result returned, so none is invented; and one summed `tokens:` line sits before `status=ok steps=<n>`.
- **Mock:** `tests/search_knowledge.rs` runs the binary against one mock server serving both `/embeddings` and `/chat/completions`, ingesting the committed fixture corpus as `demo` in an isolated `KENNEL_STATE_DIR`. The embeddings stub's vector is a function of the text — `perigee` → `[1,0,0]`, `sourdough` → `[0,0,1]`, anything else `[0,1,0]` — so the cited query scores 1.00 against `moon.md#2` and the unrelated one is orthogonal to every chunk; the chat stub captures every request body, answers a `search_knowledge` call on the turn whose last message is the user's and the recorded answer on the turn that carries the tool result. `a_cited_answer_names_the_chunk_the_tool_returned` asserts exit 0, `answer: … [moon.md#2]`, `tokens: prompt=130 completion=12 total=142`, `status=ok steps=2`, that the first request offers exactly `calculator, current_time, http_fetch, list_files, read_file, search_knowledge, unzip_file` in that order and carries the corpus instruction as its system message, that the second request's `tool`-role content carries a `moon.md#2:` line whose evidence is the perigee sentence — it contains `perigee` and `356,500`, not just the citation prefix — and that `moon.md#2` exists in the state file, so the citation resolves to a stored chunk. `an_unrelated_question_is_no_hits_and_the_answer_cites_nothing` asserts the tool result is exactly `no hits`, the answer has no bracket and the run still exits 0. `k_limits_the_tool_result_to_one_hit` sends `{"query":"Moon perigee","k":1}` and asserts exactly one hit line. `the_tool_falls_back_to_keywords_when_no_vector_clears_the_threshold` drives `{"query":"sourdough Earth"}`, whose vectors are orthogonal to every chunk, and asserts the tool still answers with keyword hits (`planets.csv#...`), which is what proves the shared auto rule's fallback branch. `a_missing_corpus_exits_1_before_any_chat_request` pins exit 1, empty stdout, the one `error: knowledge base 'ghost' does not exist` line, zero requests to either endpoint and no state file. `usage_errors_exit_2_with_the_usage_line_and_make_no_request` pins four shapes — `--corpus ""`, a whitespace-only value, a missing `--corpus` value, and `--replay <fixture> --corpus demo` — exiting 2 with the usage line and no request. Unit tests in `src/tools/search_knowledge.rs` write the result format and the anchor without a provider: `the_definition_is_derived_from_the_argument_struct` (the wire schema names `query` as required and still describes `k`), `one_hit_is_one_line_with_its_citation` and `every_hit_is_its_own_line_in_the_order_it_ranked` (both seed real chunks and assert the re-snippeted evidence, not the ranked snippet), `no_hits_is_the_exact_word`, `an_idle_corpus_answers_no_hits` (a corpus with no pinned model answers `no hits` and never embeds), `a_blank_query_is_invalid_arguments`, `a_missing_query_or_bad_json_is_invalid_arguments`, and the anchor's own cases: `the_anchor_is_the_longest_matched_term_not_the_first_short_one` (a chunk holding `the` early and `perigee` later anchors on the perigee sentence), `equal_length_terms_keep_the_query_order`, `a_chunk_with_no_query_term_has_no_anchor`, `a_chunk_with_no_query_term_keeps_the_ranked_snippet` and `a_citation_that_is_not_stored_keeps_the_ranked_snippet`.
- **Done:** `--corpus` registers the tool for that run only and `kennel tools list` never shows `search_knowledge`; a cited answer names a chunk stored in the state file and no citation is invented; an unrelated question is `no hits` with no citation and exit 0; a missing corpus is one `error:` line and exit 1 before the first request; `--replay` and `--corpus` are refused together; a blank query is an invalid-arguments tool error.

### T-v04-05 — Structure-based file tools

- **Reqs:** FR-402
- **Do:** three tools over one root, and the root is the whole confinement contract: `KENNEL_FILE_ROOT` when it is set and not empty, else the process's current directory, canonicalized on every call. There is no CLI flag. Every `path` argument is relative to that root; an absolute path and any component that is `..` are refused by name before a filesystem call, and the resolved path is canonicalized and must still start with the canonical root, so a symlink inside the tree that points outside is refused rather than followed. Every failure is a `ToolError`: `InvalidArguments` for a missing or blank `path`, `Evaluation` for everything runtime — a missing entry, a directory where a file was asked for, an escape, a cap, a corrupt archive — so `kennel tool run` prints one `error:` line and exits 1, never a panic.
  `list_files { path }` resolves an existing directory, reads one level and prints one name per line sorted by file name, with a trailing `/` on each real directory and none on a file. A symlinked directory is listed like any other entry and is never entered. A file path is `not a directory: '<path>'`.
  `read_file { path }` resolves an existing regular file and prints it as UTF-8 with a right-aligned 1-based line number, two spaces, then the line: `1  # Notes`. The padding width is the digit count of the last line number, so line 9 and line 10 line up. An empty line prints its number and no separator, so no output line ends in blank whitespace; an empty file prints nothing at all. `str::lines` semantics mean a trailing newline does not add a line, CRLF loses its `\r`, and multi-byte text is preserved with numbering unaffected. The cap is 1 MiB (1 048 576 bytes), checked on the reported size and again on the bytes actually read; invalid UTF-8 is its own named error.
  `unzip_file { path, dest? }` resolves the archive, refuses one larger than 10 MiB and refuses more than 100 entries, then makes one pass over the entries in archive order: each name is validated first, a directory entry stops there, and every other entry's **declared** uncompressed size is checked against 1 MiB and added to the declared total, which is refused over 10 MiB, before that entry's target is proved to stay inside the root: the deepest ancestor of the target that already exists is canonicalized and must still be inside, so a destination directory that is a pre-existing symlink out of the root is refused rather than followed. `dest` is relative to the root and defaults to the archive's stem, under the root — `tests/fixtures/workspace/archive.zip` extracts to `archive/`, not beside the archive. Every entry name is checked: absolute, `..`, backslash and drive-prefixed names are zip-slip and are refused with the name; `zip`'s own `enclosed_name` is the second opinion and directory entries are validated then produce no line and no directory of their own. All targets are resolved and every one is checked for an existing file (or dangling symlink) **before** the destination is created, so any existing target means `refusing to overwrite '<relative path>'` with nothing written; a second run over the same archive is therefore a no-op error, not a re-extraction. The same pass refuses a repeated target: when a second entry resolves to a target an earlier entry already claimed, the call fails with `duplicate entry target '<display>': '<first name>' and '<second name>'`, naming both entry names and the repeated relative target, again before anything is written. Extraction reads each entry through `Read::take(per_entry + 1)` and counts the bytes that actually arrive against both the per-entry and the total cap, so a header that lies about its size cannot bypass the declared check; before a written entry, its parent is created and then re-proved inside the root, the same post-creation proof the destination gets. A failure after the first entry was written is not left behind: the call removes the files it wrote and then the directories it created, deepest first, so the destination is left as the call found it, and a cleanup failure is appended to the error that caused the rollback rather than replacing it. Output is one line per extracted file, its path relative to the root, in archive order. An archive with no file entries — an empty one, or one holding only directory entries — writes nothing at all and does not create the destination directory, because a destination created for an empty archive would be a side effect the caller has to undo by hand.
  The three are registered in `tools::registry()` alongside the calculator, `http_fetch` and `current_time`, so `kennel tools list` prints seven aligned lines today (`delete_file` arrived at T-v04-06) and they travel to the agent like any other tool. `kennel tool run` prints nothing at all for an empty result, which is what makes an empty file and an empty directory one blank stdout rather than one empty line.
- **Proof:**
  ```
  $ kennel tool run list_files --args '{"path":"tests/fixtures/workspace"}'
  archive.zip
  data.csv
  notes.md
  $ kennel tool run read_file --args '{"path":"tests/fixtures/workspace/notes.md"}' | head -3
  1  # Notes
  2
  3  The service restarts on deploy.
  $ kennel tool run unzip_file --args '{"path":"tests/fixtures/workspace/archive.zip"}'
  archive/hello.txt
  $ kennel tool run unzip_file --args '{"path":"tests/fixtures/workspace/archive.zip"}'; echo "exit=$?"
  error: refusing to overwrite 'archive/hello.txt'
  exit=1
  $ rm -rf archive
  ```
  The output above is a recorded run of the shipped binary from the repository root on 2026-12-13 with no `KENNEL_FILE_ROOT` set; the second extraction is what proves nothing was rewritten, and the `rm -rf archive` is the proof's own cleanup, not the tool's. What must hold: the listing is exactly the three fixture names in that order — `archive.zip` before `data.csv` before `notes.md`, with no `.`/`..` and no directory noise; the first three lines of `notes.md` are `1  # Notes`, `2` for the blank line, `3  The service restarts on deploy.`; the extraction prints `archive/hello.txt` relative to the root and writes `<root>/archive/hello.txt` with the archive's `hello\n`; and a second extraction prints one `error:` line naming the existing target, writes nothing, and exits 1.
- **Mock:** `tests/files.rs` drives the binary with `current_dir` at the repository root and `KENNEL_FILE_ROOT` set per test to a canonicalized temp directory, so no case writes inside the repository. `the_list_files_proof_prints_the_three_fixture_entries` and `the_read_file_proof_numbers_every_line_including_the_blank_one` pin the two proof outputs byte for byte, the blank line included. Confinement: `a_traversal_path_is_refused` (`../secret`, `a/../../secret`), `an_absolute_path_is_refused` (`/etc/passwd`, `/`), `a_symlink_out_of_the_root_is_refused_and_the_file_is_not_read` (a file symlink and a directory symlink, asserting empty stdout and that the outside text never appears), and `the_env_override_moves_the_root` (the same `fixtures/workspace/notes.md` resolves under the temp root and is `no such file or directory` without the override, which is what pins cwd as the default). Shapes: `a_directory_is_listed_with_a_trailing_slash_and_a_symlink_is_listed_but_not_entered`, `a_file_path_is_not_a_directory`, `a_directory_is_not_a_file`, `an_empty_file_prints_nothing` (exit 0, empty stdout), `a_non_utf8_file_is_a_named_error`, `a_missing_path_is_a_named_error`, `a_missing_path_argument_is_invalid_arguments` for all three tools. Caps: `a_file_over_the_cap_is_a_typed_error_naming_the_limit` (1 048 577 bytes, the message names `1048576`), `an_archive_over_the_entry_cap_is_refused_before_anything_is_written` (101 entries), `an_entry_over_the_cap_is_refused_before_anything_is_written` (a 1 048 577-byte entry beside a good one, so a guard that wrote as it went would leave `archive/hello.txt` behind), and `an_archive_over_the_total_cap_is_refused_before_anything_is_written` (eleven 1 MiB entries, each under the per-entry cap, over the 10 MiB total); each asserts the destination does not exist afterwards. Zip-slip: `a_zip_slip_entry_is_refused_and_nothing_is_written_outside` builds the archive with the `zip` crate, asserts the named error, that the target outside the root does not exist and that the destination was not created, and `an_absolute_entry_name_is_refused` covers `/tmp/evil.txt`. A hostile tree rather than a hostile name: `an_entry_through_a_symlinked_destination_directory_is_refused_and_nothing_is_written_outside` pre-creates `dest/` and a `dest/out` symlink to a canonicalized second temp directory, extracts `out/new.txt` with `dest: "dest"`, and asserts exit 1, empty stdout, the `path escapes the file root: 'out/new.txt'` line, no `new.txt` outside the root and a destination still holding only the link. Nested paths and rollback: `an_archive_with_a_directory_entry_extracts_the_nested_file_and_prints_its_path` puts `sub/`, `sub/deep.txt` and `top.txt` in one archive and pins `out1/sub/deep.txt` then `out1/top.txt` in archive order with both files' contents, which is the only case that extracts through a directory entry and creates a multi-level parent; `an_archive_with_no_file_entries_creates_nothing` covers a zero-entry archive and one holding only a directory entry, asserting exit 0, empty stdout and that the destination directory was not created; `a_failure_after_the_first_entry_was_written_rolls_the_call_back` and `a_failure_mid_extraction_removes_the_destination_the_call_created` rewrite the central-directory size of a real archive's `second.txt` to four bytes over a 1 MiB body (`understate_declared_size`), so pass one sees a four-byte entry and the read fails in pass two once `sub/deep.txt` is on disk; both pin the stable `cannot read entry 'second.txt'` prefix of `lying.zip`, the first that `sub/` and its file are gone while a `keep.txt` the call found is untouched and still `keep\n`, the second that the destination the call itself created is gone too. Numbers and text: `unicode_lines_keep_consecutive_numbering` writes ten lines of multi-byte text and pins the padded output (` 1  café` … `10  z`). Overwrite: `the_default_destination_extracts_under_the_root_and_prints_the_relative_path` (and that nothing was written beside the archive), `an_explicit_destination_extracts_there` (`dest: "out/nested"`), `a_second_extraction_refuses_to_overwrite_and_changes_nothing` (the edited extracted file keeps its edited content). Duplicate targets: `a_duplicate_entry_target_is_refused_before_anything_is_written` builds an archive with `hello.txt` and `./hello.txt` and asserts the named error, empty stdout and that the destination was not created. Archives: `a_corrupt_archive_is_a_named_error`, `a_missing_archive_is_a_named_error`. Unit tests cover the pieces without a binary: `src/tools/files.rs` pins the refusals (`an_absolute_path_is_refused_before_any_filesystem_call`, `a_parent_component_is_refused_even_when_it_does_not_exist`, `a_blank_path_is_invalid_arguments`, `a_missing_entry_is_a_named_error_and_the_root_itself_resolves`, `a_symlink_that_leaves_the_root_is_refused`) and the write path (`a_new_destination_is_resolved_without_being_created`, `a_new_path_through_a_symlinked_ancestor_is_refused`, `a_wholly_new_path_under_the_root_is_inside`, `creating_a_destination_leaves_it_inside_the_root`, `a_path_inside_the_root_resolves_to_its_canonical_form`); `src/tools/read_file.rs` pins `the_width_is_the_digit_count_of_the_last_line_number`, `a_blank_line_keeps_its_number_and_nothing_else`, `an_empty_file_prints_nothing`, `unicode_lines_keep_their_text_and_consecutive_numbering` and `a_trailing_newline_does_not_add_a_line`; `src/tools/list_files.rs` pins `a_directory_is_marked_with_a_trailing_slash_and_a_file_is_not` and `an_empty_directory_renders_nothing_at_all`; `src/tools/unzip_file.rs` pins `an_absolute_entry_name_is_zip_slip`, `a_climbing_entry_name_is_zip_slip`, `a_backslash_or_drive_prefixed_entry_name_is_zip_slip`, `a_relative_entry_name_is_accepted`, `a_blank_entry_name_is_refused`, `the_total_cap_is_exact_and_never_overflows` (exactly the cap, one over, and `u64::MAX` without a panic) and `the_default_destination_is_the_archive_stem_under_the_root`, plus `a_parent_refused_in_pass_two_rolls_back_the_entry_written_before_it`, which drives `extract` with the tree as it is after a parent became a symlink out of the root, and asserts the refusal, the first entry gone and the pre-existing destination still there. `tests/tools.rs` pins the grown registry: `the_tools_list_command_prints_the_seven_aligned_lines` and the two unknown-name lines, `tests/mcp.rs` builds its expected tool array in name order so the file tools interleave with `mcp:stub:*`, and `tests/search_knowledge.rs` pins the eight names a `--corpus` run offers.
- **Done:** all three tools are registered and visible in `kennel tools list`; the proof commands print the lines above from the repository root; traversal, absolute paths and a symlink escape are typed errors with no read; zip-slip, a target reached through a destination symlink, the entry, per-entry and total caps and the 1 MiB read cap are typed errors with nothing written; an existing target or a target a second entry repeats is refused before extraction; a failure after the first entry was written removes what the call created and leaves the destination as it found it; an archive with no file entries extracts nothing and leaves the root as it found it; unicode numbering holds; every failure is a tool error, not a panic.

### T-v04-06 — Tool callbacks and approval

- **Reqs:** FR-601, FR-604
- **Do:** The loop brackets each tool call with one `ToolCallbacks` pair (`src/callbacks.rs`). `before_tool` returns `ToolDecision::Run` or `ToolDecision::Deny(text)`; a denial is the early exit — the tool never runs and `text` is the observation handed to `after_tool`, whose return is what the model reads and the CLI prints. `after_tool` sees the observation once, after a run, a tool error or a denial, and returns the text the log and the model receive. The hooks are consulted only for a call whose arguments are a JSON object: an unparseable call keeps T-v03-05's `invalid arguments: …` observation and never prompts, because there is no call to approve and no result to cap. `Agent::new` installs `TruncateResults`, so a run that installs nothing still caps an oversized observation; `with_callbacks` replaces the pair, and `Approval` caps as well. The cap is 65 536 bytes including its marker: an observation over it keeps the head that fits beside `\n… [truncated]`, backs up to a UTF-8 boundary and appends the marker, so the result is at most the cap and the cut is visible to the model. The one exception is a successful call to the configured output tool: `before_tool` still applies, so approval still gates it, but its result bypasses `after_tool` because that result is the run's answer, not an observation — truncating a schema-valid payload over the cap would hand back malformed JSON while the run reported `ok`.
  `Approval` is the CLI's pair: it does the same cap and adds the operator gate. `--approve <tool[,tool…]>` is repeatable, comma-separated and trimmed; an empty entry anywhere — a blank value, a leading or trailing comma, a whitespace-only value — is a usage error and exits 2 before any request. A name the registry does not carry is not rejected; it simply never matches, so the flag narrows a run rather than validating it. For a call whose name is listed, the CLI writes `approve <tool> <compact-json-args>? [y/N] ` to stderr and reads one line from stdin. Only `y` or `yes`, in any case, approve; an empty line, `n`, EOF, a read error or a prompt that cannot be written deny, so a closed stream is never consent. The CLI installs `Approval` only when at least one name is listed; an ungated run keeps `TruncateResults`, so the cap is the same either way. The prompt appears only for listed tools and stdout stays the answer. `--approve` with `--replay` is allowed: approval reads the terminal, not the provider.
  A denial is a `ToolStatus::Error` result whose content is exactly `denied by operator`; the display carries no `error: ` prefix, so `[tool] delete_file {"path":"notes.md"} -> denied by operator` reads as a refusal rather than a crash, and the model reads the same text on its next turn. The run continues and is not failed. Durable approval records, an inbox and a resume flow are v0.8 (T-v08-08); the local pause/resume form is T-v05-04.
  `delete_file { path }` is the gated example: it never touches the filesystem, refuses a blank `path` as invalid arguments, and otherwise answers `deleted '<path>' (example tool: no file was removed)`. It is registered in `tools::registry()` beside the other built-ins, so `kennel tools list` prints seven aligned lines.
- **Proof:**
  ```
  $ printf 'n\n' | kennel ask "Delete notes.md" --approve delete_file --replay tests/fixtures/approval.json
  approve delete_file {"path":"notes.md"}? [y/N] [tool] delete_file {"path":"notes.md"} -> denied by operator
  answer: The file was not deleted.
  tokens: prompt=150 completion=15 total=165
  status=ok steps=2
  ```
  The run is replay, so it is keyless, offline and deterministic: `tests/fixtures/approval.json` fixes the `delete_file {"path":"notes.md"}` call (prompt 120, completion 10) and the text answer (prompt 30, completion 5), which sum to the 165 above. The prompt has no trailing newline, so the `[tool]` line follows it directly when stdin is a pipe; on a terminal the operator's `n` and Enter sit between the two. What must hold: the prompt names the listed tool and its compact arguments; the model's call is not executed and the line says `denied by operator`; the answer is the fixture's text with `[tool]` and the prompt on stderr; the exit is 0 and the status is `ok` on step 2, so a denial is an observation rather than a failed run.
- **Mock:** `tests/callbacks.rs` drives both halves offline. The loop half uses a scripted `Chat`: `an_allowed_call_runs_between_before_and_after` pins `before`, the tool, then `after`; `a_denied_call_never_runs_and_the_run_continues` pins `before`, then `after`, with the probe's execution flag untouched, the stored result `(Error, "denied by operator")` and the next request carrying that text; `the_default_agent_truncates_the_result_the_log_and_the_model_see` returns `"x".repeat(1024 * 1024)`, and pins the stored result and the next request's `tool` message to `truncate_result`, at most `MAX_TOOL_RESULT_BYTES` and ending with the marker. The CLI half uses replay: `the_cli_prompts_and_a_denial_is_the_observation_the_model_reads` pins the exact stdout above and the stderr `approve delete_file {"path":"notes.md"}? [y/N] [tool] delete_file … -> denied by operator`; `a_denied_unzip_writes_nothing_and_an_approved_one_extracts` gates the real `unzip_file` with the same archive and asserts the denied run leaves `archive/` absent while `y` writes `archive/hello.txt` with `hello\n`, which is the side-effect proof; `a_tool_outside_the_approval_list_never_prompts` runs the delete_file replay under `--approve calculator` and asserts no prompt and the delete_file message; `an_empty_approve_entry_is_a_usage_error_and_makes_no_request` covers `""`, `delete_file,`, `,delete_file` and `" "`, and `a_missing_approve_value_is_a_usage_error` covers the flag with no value — all exit 2 with the usage line, empty stdout and no request. `a_structured_answer_over_the_cap_is_not_truncated` runs a structured-output agent with a schema-valid payload over `MAX_TOOL_RESULT_BYTES`, and asserts the answer and the stored result are the whole payload, longer than the cap and without the marker. `a_multi_tool_approval_list_prompts_for_each_listed_tool` runs the two-call replay under both `--approve "unzip_file, calculator"` and repeated `--approve` flags, and asserts two exact prompts, two denials and no extracted archive. `src/callbacks.rs` unit tests pin the cap exactly (the cap is returned whole, one byte over keeps the budget beside the marker, a multi-byte cut backs up to a boundary, and every truncated result is at most the cap), the gate (an unlisted tool makes no prompt, a listed one prompts with its name and compact arguments, `y`/`Y`/`yes`/`YES` approve, and `n`/an empty line/EOF deny), and `after_tool` truncating a 1 MB result through `Approval` as well. `src/tools/delete_file.rs` pins a blank path as invalid arguments and the message that names the path and says nothing was removed. `tests/tools.rs` pins the seven-line `kennel tools list` and the grown available list, and `tests/search_knowledge.rs` pins the eight names a `--corpus` run offers.
- **Done:** the prompt appears only for listed tools and only for a parsed call; a denial never executes the tool and is the observation the model reads, with the run still exiting 0; `unzip_file` gated and denied writes nothing while the same call approved extracts; an oversized observation is capped at 65 536 bytes including its marker in both the log and the next request, while a schema-valid structured answer over the cap is stored and printed whole; a comma-separated or repeated `--approve` gates every named tool; `delete_file` is visible in `kennel tools list` and never touches the filesystem; an empty `--approve` entry or a missing value is a usage error; durable approval records are v0.8.

---

## v0.5 — Memory

The answer to context growth, continuity and persistence. Session and memory state live in the local CLI state file from v0.4; v0.8 imports them into the platform store.

**Gate:** `kennel ask --session demo "What is my name?"` prints the name after a fresh process.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v05-01 | Context strategies | L | T-v03-04 |
| T-v05-02 | Token counting | S | T-v05-01 |
| T-v05-03 | Sessions and continuation | M | T-v05-01 |
| T-v05-04 | Pause and resume a pending tool call | M | T-v05-03 |
| T-v05-05 | Long-term memory | L | T-v05-03 |
| T-v05-06 | Recall | M | T-v05-05 |

### T-v05-01 — Context strategies

- **Reqs:** FR-502
- **Do:** `src/memory.rs` holds the policy surface. `Policy` is `Off`, `Sliding { keep }`, `Compact`, `Summarize` or `Hierarchical { recent }`, and `Policy::parse` accepts exactly `off`, `sliding:N`, `compact`, `summarize` and `hierarchical:N` with `N >= 1`; `compact:1`, `sliding:0` and an unknown name are usage errors (exit 2 with the usage line; the library's `PolicyError` names the rejected value and the parse table pins it). `build_request(context, policy) -> Built { contents, strategy, kept, dropped }` is pure: it reads the context and returns the content items one request carries, and it never appends, rewrites or removes an event, so the log a caller folds afterwards is the log it passed in. Counts are wire messages — the messages `LlmRequest` renders — not log events; `kept + dropped` is what the full log would have produced, and the instruction message belongs to the agent and is not counted.
  `src/agent.rs` gains the seam the policy plugs into: `BeforeLlm::before_llm(&mut ExecutionContext, &mut LlmRequest, &dyn Chat) -> BeforeLlmOutcome { usage, effect }` where `effect` is `HookEffect`: `Continue { report }`, `Answered { response, report }` or `Failed(error)`, installed with `Agent::with_before_llm`. Hooks run in installation order after the loop has built the full request from the fold and before its messages are rendered to the wire. A hook may rewrite the request, answer in place of the provider, report what it did (`ContextReport { strategy, applied, kept, dropped, threshold }`) or end the run; provider work a hook did itself is summed into the run's totals even when it fails. `Agent::run` and `Agent::step` take `&mut self`, because a hook keeps state between steps.
  `ContextOptimizer` implements the hook. `off` short-circuits before estimating (the default policy never renders the full wire just to discard the number); otherwise it measures the full request first and applies the policy only when the estimate is at least the threshold, so a small conversation is sent unchanged and `off` never narrows anything. The projection is memoized for one key — the log length, the policy and the threshold — so a repeated step over an unchanged log rebuilds nothing; a summary policy calls the summarizer only on a cache miss and stores the summary text and the covered item index in `context.state` (`context.summary`, `context.covered`). A failed summary returns `SummaryError { error, usage }` without caching, and that usage is still charged to the run. The threshold is `--context-threshold <tokens>`, else `KENNEL_CONTEXT_THRESHOLD`, else `[context] threshold`, default 50 000, and `0` applies the policy on every request. The summarizer model is `--context-model <name>`, else `KENNEL_CONTEXT_MODEL`, else `[context] model`, default the chat model. `--replay` with a summary policy is a usage error, because replay fixes every provider response and the summarizer would need a call the fixture does not contain. The summarizer reads a preview, not the middle — 500 chars per message, 200 per tool result, tool-call arguments whole (ADR 0007).
  The four strategies. `sliding:N` keeps the first user turn verbatim, then the trailing `N` wire messages after it, and drops a leading tool result whose call the window cut off rather than sending it orphaned. `compact` replaces every tool result older than the newest assistant turn with a per-tool reference read from the call's own arguments — `read_file` → `File content from '<path>'. Re-read if needed.`, `list_files` → `Directory listing for '<path>'. Re-list if needed.`, `http_fetch` → `Fetch result for '<url>'. Re-fetch if needed.`, `search_knowledge` → `Search results processed. Query: '<query>'. Re-search if needed.` — and leaves every other tool untouched, so the message list is unchanged and only the payloads shrink. `summarize` and `hierarchical:N` preserve the first user turn, replace the middle with one summary message, and keep the tail — for `hierarchical`, the last `N` wire messages — whole.
  Under `--trace` every request prints `context: strategy=<name> applied=<true|false> kept=<n> dropped=<n> tokens_est=<n> threshold=<n>` on stderr, then `[trace] step=N event=provider.request messages=N`; without `--trace` neither line appears. `kennel config check` reports the resolved context model and threshold (T-v01-02).
  The deliberate difference from the book is recorded in ADR 0007: `hierarchical:N` is recent-N plus summary, the task definition, not the book's token-threshold compaction→summarization waterfall, and `--context` is an explicit policy rather than an automatic mode.
- **Proof:**
  ```
  $ kennel ask "What is 6 times 7, then add the number of days in a week?" --replay tests/fixtures/multi_step.json --context sliding:2 --context-threshold 0 --trace
  answer: 49
  tokens: prompt=360 completion=50 total=410
  status=ok steps=3
  context: strategy=sliding applied=true kept=1 dropped=0 tokens_est=416 threshold=0
  [trace] step=1 event=provider.request messages=1
  [trace] step=1 event=tool.call tool=calculator args={"expression":"6*7"}
  [trace] step=1 event=tool.result ok=true output="42"
  context: strategy=sliding applied=true kept=3 dropped=0 tokens_est=426 threshold=0
  [trace] step=2 event=provider.request messages=3
  [trace] step=2 event=tool.call tool=calculator args={"expression":"42+7"}
  [trace] step=2 event=tool.result ok=true output="49"
  context: strategy=sliding applied=true kept=3 dropped=2 tokens_est=426 threshold=0
  [trace] step=3 event=provider.request messages=3
  [trace] step=3 event=provider.response final=true
  ```
  The run is keyless, offline and deterministic — the fixture fixes every provider response. Streams interleave on a terminal: stdout is the `answer:`, `tokens:` and `status=` block; stderr is the `context:` and `[trace]` block. What must hold: the answer is `49`, the status is `ok` on step 3, and the summed usage is `prompt=360 completion=50 total=410`; there are three `context:` lines, one before each `provider.request`, all with `applied=true` because the threshold is `0`; the requests carry 1, 3 and 3 messages; `kept + dropped` is 1, 3 and 5, so the third request keeps the first user turn and the newest tool-call turn while dropping the earlier call and its result; and stdout is the same answer it would be with no context flag, because the log is only read.
- **Mock:** `tests/context_policy.rs` pins the policy grammar in a parse table (each valid spelling and the rejected `compact:1`, `sliding:0`, `hierarchical:0`, an empty value and an unknown name), the sliding and hierarchical user-prefix rules, `compact`'s four per-tool reference strings and the tools it leaves alone, the optimizer's above/below-threshold behaviour and its memoized projection, purity (same context and policy produce the same request) and that the event count and contents are unchanged after a build, the estimator's own table; `prepare_summary_previews_long_messages_and_tool_results` pins the per-item preview caps; `prepare_summary_failure_carries_the_spent_usage` pins the error path's spent usage, the not-cached state and the optimizer's failed outcome. `tests/agent.rs` adds five hook tests: `a_before_llm_hook_rewrites_the_request_and_the_report`, `a_before_llm_hook_response_skips_the_provider_call`, `a_before_llm_hook_error_fails_the_run_without_a_request` (which now also pins the failed hook's spent usage in the run totals), `a_before_llm_hook_usage_is_summed_into_the_run_totals` and `a_provider_request_is_reported_before_its_response`. `tests/ask.rs` adds `context_off_still_prints_the_context_line_under_trace`, `context_sliding_reports_the_window_and_leaves_stdout_unchanged`, `context_below_the_threshold_is_not_applied_and_never_summarizes`, `a_bad_context_policy_is_a_usage_error_and_makes_no_request` and `context_summarize_makes_one_provider_call_and_sends_the_summary`. `tests/config.rs` adds `the_context_defaults_follow_the_chat_model_and_the_built_in_threshold`, `the_context_threshold_reads_the_environment`, `the_file_context_table_supplies_the_model_and_the_threshold` and `an_invalid_context_threshold_names_the_variable_and_the_value`.
- **Done:** every strategy is observable in the trace; the log is unchanged by a build; `kept + dropped` equals the full log's wire messages; the replay proof is keyless and deterministic; a hook can rewrite, answer or fail a run and its usage is summed; `config check` reports the context model and the threshold (T-v01-02); a summary policy refuses `--replay`; the summarizer prompt is capped per item; and the book's waterfall is recorded as a deliberate difference, not as pending work.

### T-v05-02 — Token counting

- **Reqs:** FR-503
- **Do:** an estimator per message and per tool definition (chars/4 by default, pluggable), recorded per request; the trace shows estimated and provider-reported counts side by side. The naive `chars/4` estimate shipped at T-v05-01 is what this task replaces with the pluggable per-message/per-tool estimator and the estimated-versus-reported trace line.
- **Proof:**
  ```
  $ kennel ask "…" --trace
  tokens: estimated=3120 reported=3187 delta=+67
  ```
- **Mock:** estimator table tests; an output test asserts both numbers are printed; an unknown estimator falls back and says so on the same line.
- **Done:** both numbers visible; the delta is not silently hidden; the fallback is named.

### T-v05-03 — Sessions and continuation

- **Reqs:** FR-501
- **Do:** `Session { id, agent, events, last_active }`; `--session <id>` continues a session across processes; `kennel session list` and `kennel session show`; `kennel state dir` prints where the state file lives; state in the local state file; no session means no history.
- **Proof:**
  ```
  $ kennel ask --session demo "My name is Ada."
  Noted.
  $ kennel ask --session demo "What is my name?"
  Ada.
  $ kennel session list
  demo  2 runs  last=2026-12-10T09:14Z
  ```
- **Mock:** two runs in one session share events; two sessions stay isolated; a run without a session starts empty; state file round trip.
- **Done:** as above; a fresh process continues; separate sessions do not leak.

### T-v05-04 — Pause and resume a pending tool call

- **Reqs:** FR-602, FR-604
- **Do:** a gated tool returns `Pending { tool_call, args }`; the run serializes its context and pending call with status `paused`; `kennel resume <run> --approve|--deny` continues in a new process without re-asking the model for the call.
- **Proof:**
  ```
  $ kennel ask "Delete notes.md" --session demo --gate delete_file
  paused run=01J9Z8Q2 tool=delete_file args={"path":"notes.md"}
  $ kennel resume 01J9Z8Q2 --approve
  resumed: tool executed
  answer: notes.md deleted
  ```
- **Mock:** pause → approve; pause → deny → the model adapts; an assertion that resume emits exactly one `tool.call` for the paused id (it is not re-requested).
- **Done:** both flows; pending state survives a new process; denial reaches the model as an observation.

### T-v05-05 — Long-term memory

- **Reqs:** FR-504
- **Do:** after a run, extract durable facts through structured output; normalize and dedupe; store with an embedding and the source run id; `kennel memory list`.
- **Proof:**
  ```
  $ kennel ask --session demo "My timezone is CET."
  Noted.
  $ kennel memory list
  timezone=CET  source=01J9Z8Q2  session=demo
  ```
- **Mock:** a stubbed extraction returns two facts, one duplicate, and asserts one row; a test asserts provenance is recorded; a restart test reads the same rows.
- **Done:** dedupe holds; every memory carries its source run; survives restart.

### T-v05-06 — Recall

- **Reqs:** FR-505
- **Do:** a `recall(query)` tool and an optional pre-call injection; a per-session toggle; results cite the memory id.
- **Proof:**
  ```
  $ kennel ask --session other "What timezone am I in?"
  CET [memory:01J9Z8Q4]
  ```
- **Mock:** fixed embeddings rank the right memory first; the toggle off removes both the tool and the injection; a query with no memory above threshold says so.
- **Done:** recall cited by id; both injection paths toggle together.

---

## v0.6 — Planning and reflection

Two tools and a recovery loop. Neither is a new engine path: both are ordinary tool calls.

**Gate:** `kennel ask "<task>" --plan --reflect --trace` prints the plan and a recovered failure.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v06-01 | `create_tasks` planning tool | M | T-v03-04 |
| T-v06-02 | `reflect` tool | M | T-v06-01 |
| T-v06-03 | Failure-recovery fixture | M | T-v06-02 |
| T-v06-04 | Integration in the trace | S | T-v06-03 |

### T-v06-01 — `create_tasks` planning tool

- **Reqs:** FR-801
- **Do:** a `create_tasks` tool taking ordered items; the plan lives in context state; `kennel ask --plan` prints steps with `pending`/`active`/`done`; the plan survives context optimization.
- **Proof:**
  ```
  $ kennel ask "Research X and write it up" --plan --trace
  plan:
    1 [pending] search sources
    2 [pending] extract findings
    3 [pending] write the summary
  ```
- **Mock:** the plan is written to state; compaction keeps it; the event log shows an ordinary `tool.call`/`tool.result` pair.
- **Done:** plan visible; survives compaction; no new loop branch.

### T-v06-02 — `reflect` tool

- **Reqs:** FR-802
- **Do:** a `reflect` tool capturing `{ failure, analysis, next_approach }`; the revision is visible in the trace and in the next request; still an ordinary tool call.
- **Proof:**
  ```
  $ kennel ask "…" --reflect --trace
  [trace] step=2 event=tool.call tool=reflect args={"failure":"search returned 0 results",...}
  [trace] step=2 event=tool.result tool=reflect ok=true
  ```
- **Mock:** asserts a `tool.call`/`tool.result` pair and no additional event kind; the next request contains the reflection text.
- **Done:** ordinary tool call; state visible; next request carries the revision.

### T-v06-03 — Failure-recovery fixture

- **Reqs:** FR-802, FR-803
- **Do:** a fixture tool that fails N times; with `--reflect` the agent records an analysis and changes approach; without it the run ends at `max_steps`.
- **Proof:**
  ```
  $ kennel ask "…" --replay fixtures/always_fails.json --reflect --trace
  [trace] step=1 event=tool.result ok=false error="404"
  [trace] step=2 event=tool.call tool=reflect
  [trace] step=3 event=tool.result ok=true
  answer: …
  status=ok steps=3
  ```
- **Mock:** two golden runs, with and without reflection; asserts `ok` versus `max_steps`.
- **Done:** recovery with reflection, failure without; both deterministic and offline.

### T-v06-04 — Integration in the trace

- **Reqs:** FR-803
- **Do:** register both tools normally; render plan and reflection inline in the trace; no special case in `step` or `act`.
- **Proof:**
  ```
  $ kennel ask "…" --plan --reflect --replay fixtures/combined.json --trace
  plan: 3 steps
  [trace] step=2 event=tool.call tool=reflect
  [trace] step=3 event=tool.call tool=create_tasks args={"items":[…]}
  answer: …
  ```
- **Mock:** golden trace for the combined fixture; a test asserts enabling both tools changes no event kind and adds no branch to the step counter.
- **Done:** combined fixture passes; trace shows both; the loop is untouched.

---

## v0.7 — Code execution

The step from predefined tools to a workspace. Kennel uses wasmtime and a run-scoped directory rather than a hosted sandbox service — same isolation requirement, different substrate (ADR 0001). The workspace therefore offers files, not a shell: there is no `bash` tool because there is no host shell inside the sandbox.

**Gate:** `kennel sandbox run fixtures/wordcount.wasm --input '{"text":"a b c"}'` prints the result and `fuel_used=…`.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v07-01 | Sandbox engine and `run_wasm` | L | T-v03-02 |
| T-v07-02 | Trap classification and adversarial limits | M | T-v07-01 |
| T-v07-03 | Register a WASM module as a tool | M | T-v07-01 |
| T-v07-04 | Run workspace and file tools | M | T-v07-01 |
| T-v07-05 | Skills with progressive disclosure | M | T-v07-03 |

### T-v07-01 — Sandbox engine and `run_wasm`

- **Reqs:** FR-901, FR-902, FR-903
- **Do:** a wasmtime engine with a per-instance store; memory cap (default 128 MB), fuel and an epoch timeout; no WASI network; a `run_wasm` tool with JSON in and out; `kennel sandbox run <module.wasm> --input '<json>'` prints the result and the limits used.
- **Proof:**
  ```
  $ kennel sandbox run fixtures/wordcount.wasm --input '{"text":"a b c"}'
  {"words":3}
  fuel_used=18422 memory_peak_kb=512
  ```
- **Mock:** a module fixture with the JSON ABI; output-size cap; an import table assertion proving no network import exists; a test that the instance is dropped after the call.
- **Done:** runs inside the sandbox; no network import; limits reported.

### T-v07-02 — Trap classification and adversarial limits

- **Reqs:** FR-902, FR-904
- **Do:** classify fuel exhaustion, memory growth, epoch timeout and a guest trap; each becomes a distinct tool error; adversarial fixtures: infinite loop, memory bomb, malformed JSON, output flood.
- **Proof:**
  ```
  $ kennel sandbox run fixtures/infinite_loop.wasm --fuel 1000000
  error: fuel exhausted after 1000000 units
  $ kennel sandbox run fixtures/memory_bomb.wasm
  error: memory limit exceeded (128 MB)
  ```
- **Mock:** one fixture per trap class asserts its own message; the host RSS is sampled around each run and must stay under the test budget; no test may abort the process.
- **Done:** distinct messages; host survives every fixture; limits measured, not assumed.

### T-v07-03 — Register a WASM module as a tool

- **Reqs:** FR-407
- **Do:** register a `.wasm` module with a declared JSON schema as a tool; the agent sees it like any other tool; the call runs in the sandbox with the same limits.
- **Proof:**
  ```
  $ kennel tools add fixtures/wordcount.wasm --name wordcount --schema fixtures/wordcount.schema.json
  registered wordcount (wasm)
  $ kennel ask "Count the words in 'a b c'" --tools wordcount
  3
  ```
- **Mock:** registry entry and schema passthrough; a call through the agent asserts the sandbox path was used; a missing module is a load error, not a run error.
- **Done:** the agent calls it; limits apply; the schema is the registered one, not a guess.

### T-v07-04 — Run workspace and file tools

- **Reqs:** FR-905, FR-402
- **Do:** a directory per run; read, write and list confined to it; optional read-only mounts; cleanup on exit and by retention; `--workspace-dir` prints the path.
- **Proof:**
  ```
  $ kennel ask "Write the word count to out.txt" --workspace-dir
  workspace=/…/runs/01J9ZA31
  answer: wrote out.txt
  $ cat /…/runs/01J9ZA31/out.txt
  3
  ```
- **Mock:** run A cannot read run B's directory; traversal and symlink escapes blocked; cleanup removes the directory; a read-only mount rejects writes.
- **Done:** confinement proven by test; cleanup verified; no host path outside the workspace is reachable.

### T-v07-05 — Skills with progressive disclosure

- **Reqs:** FR-406
- **Do:** a skills directory with `SKILL.md` (name, one-line description, body); the prompt receives name and description only; a `read_skill` tool fetches the body on demand.
- **Proof:**
  ```
  $ kennel skills list --skills ./skills
  pdf-merge  Merge PDFs into one file  (body 4.1 KB)
  $ kennel ask "Merge these PDFs" --skills ./skills --trace
  [trace] step=1 event=tool.call tool=read_skill args={"name":"pdf-merge"}
  ```
- **Mock:** asserts the prompt contains only the summaries (byte count), the body is read only when called, and a missing skill is a tool error.
- **Done:** prompt size bounded; body on demand; the trace shows both.

---

## v0.8 — Multi-agent and the platform

Multi-agent orchestration is the last capability, and the point where the platform begins. It starts here because a tree of runs, costs and children is the first thing that cannot be operated from a terminal. The CLI state from v0.4/v0.5 is imported into the store on first boot.

**Gate:** `kennel runs tree <parent-id>` prints the parent run and its three children (sequential, parallel, loop).

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v08-01 | Sequential, parallel and loop workflows | L | T-v03-04 |
| T-v08-02 | Agent-as-tool, transfer and the agent tree | L | T-v08-01 |
| T-v08-03 | A2A server and client | L | T-v08-02 |
| T-v08-04 | Platform shell: schema, run/event store, auth | L | T-v08-03 |
| T-v08-05 | Worker, live trace, cancel, recovery | L | T-v08-04 |
| T-v08-06 | Dashboard, run tree and screens | L | T-v08-05 |
| T-v08-07 | Budgets and schedules | L | T-v08-05 |
| T-v08-08 | Approvals inbox and expiry | M | T-v08-05 |
| T-v08-09 | MCP via `rmcp`: HTTP and client replacement | M | T-v02-04 |

### T-v08-01 — Sequential, parallel and loop workflows

- **Reqs:** FR-1001
- **Do:** a workflow definition over existing agents in sequential, parallel and loop form; loop stop conditions (max iterations, model-declared done) with a hard cap; `kennel run workflow <file>`; child outputs in order.
- **Proof:**
  ```
  $ kennel run workflow fixtures/wf-seq.toml
  [1] researcher -> "three sources found"
  [2] writer -> "draft written"
  done 2 steps
  ```
- **Mock:** one fixture per pattern; bounded concurrency; a loop cap test; a workflow step that is itself a workflow.
- **Done:** three patterns from one file format; compose works; no unbounded loop.

### T-v08-02 — Agent-as-tool, transfer and the agent tree

- **Reqs:** FR-1002, FR-1003, FR-1004
- **Do:** an `AgentTool` adapter with isolated context returning only the child's output; a `transfer_to_agent` tool sharing context; tree validation (unique names, no cycles); child runs linked to their parent.
- **Proof:**
  ```
  $ kennel ask "Research and write" --tree --trace
  agent:orchestrator
    agent:researcher (tool) -> "three sources found"
    agent:writer (transfer) -> "draft written"
  ```
- **Mock:** a child cannot see parent events (isolation); a transfer does share them; a cycle and a duplicate name are rejected at load; child totals roll up.
- **Done:** both patterns; tree printed; invalid trees rejected before a run starts.

### T-v08-03 — A2A server and client

- **Reqs:** FR-1006
- **Do:** the card at `/.well-known/agent.json`; task send and task get mapped to a run; a client tool that calls a remote agent; a token for auth. The subset is fixed by PRD §11 decision 2.
- **Proof:**
  ```
  $ curl -s localhost:9999/.well-known/agent.json | jq -r .name
  math_expert
  $ kennel ask "What is 2+2 via the remote agent?" --a2a http://localhost:9999
  4
  ```
- **Mock:** a conformance fixture for the card and the task exchange; an unauthenticated call is rejected; a timeout is a tool error.
- **Done:** remote call works; the card matches the fixture; auth enforced; the spike's revision pinned in the ADR.

### T-v08-04 — Platform shell: schema, run/event store, auth

- **Reqs:** FR-101, FR-102, FR-103, FR-104, FR-105, FR-106, FR-202, FR-1401, FR-1402, FR-1403, FR-1404
- **Do:** migrations for the PRD §4 tables; the run/event store; agent and version authoring with immutable versions and validation; login, API tokens, route guard and failed-login limit; import the local CLI state; `kennel db migrate`, `kennel serve`.
- **Proof:**
  ```
  $ kennel db migrate
  migrated 17 tables
  $ kennel serve &
  listening on 127.0.0.1:3000
  $ curl -s -o /dev/null -w '%{http_code}\n' localhost:3000/runs
  302
  ```
- **Mock:** migration up/down; request tests for anonymous redirect, token auth, agent create/validate, version immutability; the imported state appears once and only once.
- **Done:** schema applies and reverses; anonymous access redirects; editing creates a new version and leaves the old one runnable.

### T-v08-05 — Worker, live trace, cancel, recovery

- **Reqs:** FR-1101, FR-205, FR-208, FR-209, FR-1303, FR-202, FR-301, FR-302
- **Do:** a run is enqueued with `run_id` only; the worker claims atomically, heartbeats per step, resumes from events; an SSE endpoint tails by `seq`; cancel between steps; a startup task requeues stuck runs. Provider deltas are relayed as `provider.delta` events so the live view renders text as it arrives.
- **Proof:**
  ```
  $ kennel run start --agent demo --input "What is 2 + 2?"
  run=01J9ZB44 status=queued
  $ curl -sN localhost:3000/runs/01J9ZB44/events/stream | head -4
  data: {"seq":1,"kind":"run.started"}
  data: {"seq":2,"kind":"step.started"}
  data: {"seq":3,"kind":"provider.request"}
  data: {"seq":4,"kind":"provider.response"}
  ```
- **Mock:** double enqueue yields one execution; a killed worker resumes without repeating a tool side effect; two SSE clients at different cursors see the same order.
- **Done:** live trace; cancel; recovery; no duplicate effects.

### T-v08-06 — Dashboard, run tree and screens

- **Reqs:** FR-1005, FR-1301, FR-1302, FR-1305, FR-1306, FR-1309, FR-1310
- **Do:** the dashboard; agents index/edit/versions/diff; run detail with child runs nested and collapsible; sessions, corpus and settings screens; server-side pagination; no JS build step; `kennel runs tree <id>` prints the same tree from the store for a terminal proof.
- **Proof:**
  ```
  $ kennel runs tree 01J9ZB44
  01J9ZB44  demo  "Research and write"
  ├── 01J9ZC01  researcher
  ├── 01J9ZC02  writer
  └── 01J9ZC03  reviewer
  $ curl -s localhost:3000/runs/01J9ZB44 | grep -c 'data-run-id'
  4
  ```
- **Mock:** a request test per screen; a query-count assertion for the tree page (no N+1); pagination boundaries.
- **Done:** a three-run tree renders; every screen works with JS off; counts come from indexed queries.

### T-v08-07 — Budgets and schedules

- **Reqs:** FR-1501, FR-1502, FR-1503, FR-1504, FR-1101, FR-1102, FR-1103, FR-1104, FR-1307
- **Do:** per-version token and USD budgets plus a daily cap; enforcement before each provider call using spend plus an estimate; `budget_exceeded` with the amount recorded; cron schedules with next-run, pause/resume, duplicate suppression, no backfill.
- **Proof:**
  ```
  $ kennel run start --agent demo --budget 0.01 --input "…"
  run=01J9ZB90 status=budget_exceeded spent=$0.0104
  $ kennel schedule add --agent demo --cron "0 9 * * *" --tz Europe/Berlin
  next=2026-12-11T08:00:00Z
  ```
- **Mock:** no provider call after the cap; two ticks in one window enqueue one run; a missed window is skipped; the next-run time is correct across a DST boundary.
- **Done:** the hard stop; one run per window; spend visible.

### T-v08-08 — Approvals inbox and expiry

- **Reqs:** FR-601, FR-602, FR-603, FR-604, FR-605, FR-606, FR-1304
- **Do:** `waiting_approval` as a persisted state; an approval row per gated call; the inbox; approve and deny resume by enqueue; a configurable expiry task; decisions are immutable and attributable.
- **Proof:**
  ```
  $ curl -s localhost:3000/approvals | grep -c 'delete_file'
  1
  $ kennel approvals approve 01J9ZBA7
  run=01J9ZB44 status=queued
  ```
- **Mock:** approve, deny and expire flows; a double decision is rejected; the worker exits without consuming a step.
- **Done:** three flows correct; decision immutable; the trace shows the decision once.

### T-v08-09 — MCP via `rmcp`: HTTP transport and client replacement

- **Reqs:** FR-403
- **Do:** adopt `rmcp` (client, stdio and streamable-HTTP transports) and replace the hand-written transport in `src/mcp.rs` for both transports at once. v0.8 already brings tokio with the platform, so the runtime cost is no longer incremental. Delete the hand-written JSON-RPC framing and handshake. Keep the observable contract unchanged: `mcp:<server>:<tool>` namespacing, the server's `inputSchema` passed through unmodified, per-call timeout, typed tool observations, `kennel mcp list --command|--url`, `kennel ask --mcp|--mcp-url`, and `--name`. Map `rmcp` errors into the existing `ToolError` path.
- **Proof:**
  ```
  $ kennel mcp list --url http://127.0.0.1:8765/mcp
  mcp:remote:add   Add two numbers
  $ kennel ask --mcp-url http://127.0.0.1:8765/mcp "Add 2 and 3 with the add tool."
  5
  ```
- **Mock:** an `rmcp` server (the crate's server feature) over stdio and streamable HTTP; asserts listing, a call, a typed timeout, and a dead endpoint as a tool error; asserts the hand-written framing is gone from `src/mcp.rs`.
- **Done:** both transports run through `rmcp`; the hand-written transport is deleted; namespacing, schema pass-through and error observations are unchanged; ADR 0004's supersession is recorded.

---

## v0.9 — Evaluation

The plan closes with measurement. By the time this version starts, everything needed to measure exists: ordered traces, a store, and multi-step runs to turn into cases.

**Gate:** `kennel eval gate --dataset smoke --version 3 --min-score 0.8` exits 1 and names the failing case.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v09-01 | Spans and OTLP export | M | T-v08-05 |
| T-v09-02 | Metrics | M | T-v09-01 |
| T-v09-03 | Datasets and cases from runs | M | T-v08-06 |
| T-v09-04 | Rubrics and the eval runner | L | T-v09-03 |
| T-v09-05 | LLM-as-judge | M | T-v09-04 |
| T-v09-06 | Eval UI and the regression gate | M | T-v09-05 |

### T-v09-01 — Spans and OTLP export

- **Reqs:** FR-1201
- **Do:** spans for run, step, provider call and tool call with duration and attributes; an OTLP exporter behind a flag, off by default; no provider or tool payload containing a secret.
- **Proof:**
  ```
  $ kennel trace export --run 01J9ZB44 --format jsonl | wc -l
  12
  ```
- **Mock:** the span tree shape; the exporter is off unless configured; a redaction test over exported attributes.
- **Done:** spans exist for all four levels; export works with a local collector; nothing secret leaves.

### T-v09-02 — Metrics

- **Reqs:** FR-1202
- **Do:** runs by status, tokens and USD per day, p50/p95 duration, queue depth, failure count; single-query aggregates; `kennel metrics` prints the table.
- **Proof:**
  ```
  $ kennel metrics --days 1
  runs=42 ok=38 failed=3 max_steps=1  tokens=184k  cost=$0.71  p50=1.9s p95=6.4s
  ```
- **Mock:** a seeded fixture asserts every number; a query-count test asserts a constant number of queries regardless of rows.
- **Done:** numbers match the fixture; query count constant; the dashboard reads the same aggregates.

### T-v09-03 — Datasets and cases from runs

- **Reqs:** FR-1203
- **Do:** create a case from a run (input, expected, failure tag), a manual editor, CSV import/export; a fixed failure-tag list from an open-coding pass over failed runs.
- **Proof:**
  ```
  $ kennel eval case add --run 01J9ZB44 --tag wrong-tool
  case 7 added to dataset smoke (1 new, 7 total)
  ```
- **Mock:** CSV round trip; an unknown tag is rejected with the allowed list; a case keeps its source run id.
- **Done:** a failed run becomes a case in one command; tags are closed; provenance kept.

### T-v09-04 — Rubrics and the eval runner

- **Reqs:** FR-1204, FR-1205
- **Do:** a rubric per case (pass/fail first, optional graded criteria); a background eval over a dataset against a pinned version; aggregate score and cost; cancellation.
- **Proof:**
  ```
  $ kennel eval run --dataset smoke --version 3
  7/10 passed  score=0.70  cost=$0.042
  ```
- **Mock:** a 50-case fixture respects concurrency and budget caps; results are deterministic with a stub; a cancelled run stops.
- **Done:** score and cost as above; concurrency bounded; cancellation leaves a usable partial run.

### T-v09-05 — LLM-as-judge

- **Reqs:** FR-1206
- **Do:** a rubric judge with its own model configuration (PRD §11 decision 6), rationale stored, a fixed prompt, one retry on a malformed verdict.
- **Proof:**
  ```
  $ kennel eval run --dataset smoke --version 3 --judge
  case 4  fail  rationale="expected 7006652, answer cited 7006653"
  ```
- **Mock:** a fixed judge response reproduces the same score and rationale; a malformed verdict retries once then fails the case, not the run.
- **Done:** rationale stored; reproducible under a stub; judge model independent of the agent model.

### T-v09-06 — Eval UI and the regression gate

- **Reqs:** FR-1207, FR-1308
- **Do:** dataset list, eval run detail, a side-by-side comparison of two versions, and `kennel eval gate` exiting non-zero below the threshold; the CI form documented.
- **Proof:**
  ```
  $ kennel eval gate --dataset smoke --version 3 --min-score 0.8; echo "exit=$?"
  regression: 7/10 < 0.80 (failed: case 4 wrong-tool)
  exit=1
  ```
- **Mock:** the gate passes at 0.9 and fails at 0.7 with matching exit codes; the comparison page shows score and cost deltas.
- **Done:** a regression blocks; the failing case is named; the UI shows both versions.

---

## v1.0 — Operable (hardening)

No new capability. The system that exists must survive a day, a restart and a disk.

**Gate:** `kennel soak --hours 24` prints `soak ok` with peak RSS inside the budget; `kennel backup restore --verify` prints `checksum ok`.

| ID | Task | Size | Deps |
|---|---|---|---|
| T-v10-01 | Retention, archive and the performance harness | M | T-v08-05 |
| T-v10-02 | Container image and verified backup | M | T-v08-04 |
| T-v10-03 | 24-hour soak | M | T-v10-01 |
| T-v10-04 | Hardening and release checklist | M | T-v10-02, T-v10-03 |

### T-v10-01 — Retention, archive and the performance harness

- **Reqs:** §6.1, §6.3, §10
- **Do:** 90-day event retention by default; archive completed runs to a second SQLite file; vacuum schedule; a harness with 100k runs and 1M events measuring list, tail, dashboard and append.
- **Proof:**
  ```
  $ kennel db archive --before 90d
  archived 412 runs, 1.2M events
  $ kennel bench --runs 100000
  runs.list.p95=64ms  events.tail.p95=11ms  event.append.p95=2ms
  ```
- **Mock:** an archived run is still readable; thresholds fail CI when exceeded; the archive file opens independently.
- **Done:** disk bounded under a simulated 90-day load; numbers recorded in `docs/architecture.md`.

### T-v10-02 — Container image and verified backup

- **Reqs:** §6.1, §6.2
- **Do:** multi-stage build with LTO and strip; a runtime image with a volume for SQLite and uploads; Litestream WAL shipping; a restore procedure; `kennel backup restore --verify`.
- **Proof:**
  ```
  $ docker run --rm kennel:v1.0 --version
  kennel 1.0.0
  $ kennel backup restore --verify
  checksum ok (1.2 GB, 412 runs)
  ```
- **Mock:** a restore drill in CI against a seeded database compares a checksum of the seeded rows.
- **Done:** image boots on a 2 GB VM; restore verified; procedure in the operations guide.

### T-v10-03 — 24-hour soak

- **Reqs:** §6.1, §9
- **Do:** scheduled and manual runs for 24 hours on the target VPS class; track RSS, database growth, error rate and queue lag.
- **Proof:**
  ```
  $ kennel soak --hours 24
  soak ok runs=288 rss_peak=198MB db=412MB errors=0 queue_lag_max=3s
  ```
- **Mock:** a 10-minute scaled-down soak in CI asserts no leak beyond a fixed slope and no stuck run.
- **Done:** 24 hours inside the memory budget; numbers recorded; any tuning task filed, not guessed.

### T-v10-04 — Hardening and release checklist

- **Reqs:** §6.4, §12
- **Do:** review auth, CSRF, SSRF, WASM limits, secret handling and approval tampering; secure cookies behind TLS; fail-fast on a default secret; dependency and license audit; `kennel doctor --production` runs the checklist; the §12 walkthrough.
- **Proof:**
  ```
  $ kennel doctor --production
  config ok  secrets ok  cookies ok  limits ok  backup ok
  $ cargo deny check
  advisories ok  licenses ok  bans ok
  ```
- **Mock:** a production-config test asserts startup fails on a default secret and on a missing encryption key.
- **Done:** no open high-severity finding; every §12 criterion linked to evidence; tag `v1.0.0`.

---

## What is deliberately absent

- **No HTTP server, database schema for runs, dashboard, auth, budgets, approvals inbox or scheduler before v0.8.** The v0.4/v0.5 state file is CLI state.
- **No crate split before the platform exists.** One binary, one `Cargo.toml`, modules added by the version that needs them (see `docs/architecture.md` §1).
- **No CI beyond fmt, clippy and test until v0.1's gate is green.** The gate matrix grows with the version that needs it.
- **HTTP MCP transport until T-v08-09.** v0.2 ships a hand-written stdio client; T-v08-09 replaces it with `rmcp` and adds HTTP (ADR 0004).
- **No task for a type nobody uses yet.** If a task ships a type with no command and no test, it is in the wrong place.

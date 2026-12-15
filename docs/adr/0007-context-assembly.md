# ADR 0007 — Context assembly

- **Status:** Accepted
- **Date:** 2026-12-14
- **Applies:** v0.5 (T-v05-01), and every later request the loop builds — sessions (T-v05-03) and long-term memory (T-v05-05) add state, not a second request path.

## Context

FR-502 requires the agent to keep a long run inside the provider's context window: a sliding window, compaction of old tool results, summarization, or a hierarchical mix. The loop already rebuilds each request from the folded event log (architecture §5), so the question is where a strategy belongs without making the log a cache or the loop aware of strategy names.

Two opposite failures are available. Building a shortened request inline in `Agent::step` would put a policy inside the loop and make the request no longer a function of the log alone. Storing a projected request or a truncated log would make what was sent a second source of truth beside the log, and a resume would have to reconcile two histories.

The book this task's strategies are drawn from also describes a different shape for the last of them: a token-threshold waterfall that compacts and then summarizes, and context management as a mode the agent enters. The task defines `hierarchical:N` as recent-N plus summary, and `--context` as one named policy. That difference is deliberate and is recorded below, not left as work.

## Decision

**A pure builder plus a before-LLM hook.** `build_request(context, policy)` in `src/memory.rs` takes the folded context — the single flatten rule `ExecutionContext::contents()` — and a policy and returns `Built { contents, strategy, kept, dropped }`. It reads the log and never appends, rewrites or removes an event, so the log a caller folds afterwards is the log it passed in. The loop exposes one seam, `BeforeLlm::before_llm(&mut ExecutionContext, &mut LlmRequest, &dyn Chat) -> BeforeLlmOutcome`, installed with `Agent::with_before_llm`. The loop builds the full request from the log first, then runs the hooks in order, then renders the surviving request to the wire. A hook may rewrite the request, answer instead of the provider, or fail the run, and provider work it does itself is summed into the run's totals. The outcome is exclusive — `BeforeLlmOutcome { usage, effect }` with `effect` one of `HookEffect::Continue`, `Answered` or `Failed` — and `usage` is summed even when the hook fails. `ContextOptimizer` is the policy as a hook; the loop knows nothing about strategies.

**The policy is explicit, not automatic.** `--context <policy>` accepts exactly `off`, `sliding:N`, `compact`, `summarize` and `hierarchical:N`, with `N >= 1`, parsed by `Policy::parse`. `off` is the default and sends the whole log. Compaction and summarization are therefore something an operator asks for, not a mode the binary enters on its own.

**A threshold gates the work, not the policy.** `ContextOptimizer` estimates the full request before applying anything and applies only when the policy is not `off` and the estimate is at least the threshold. The threshold is `--context-threshold <tokens>`, else `KENNEL_CONTEXT_THRESHOLD`, else `[context] threshold`, default 50 000, and `0` means every request is projected. Below the threshold the request is sent unchanged and the trace says `applied=false`; a small conversation pays nothing for a policy it does not need. `off` short-circuits before the estimate, so the default policy pays no full wire render for a number it cannot use.

**Counts are wire messages, and the first user turn survives.** `kept + dropped` is the number of messages the full log would have rendered; `kept` is what the request carries. The instruction message belongs to the agent and is not counted. Every strategy preserves the first user turn verbatim, and the sliding and summary policies start their window after it, so the original question is never cut or summarized away and a request built from a log with a user turn is never empty; `compact` removes no message at all. `sliding:N` keeps the trailing `N` messages and drops a leading tool result whose call the window cut off rather than sending an orphan the provider would reject; `summarize` and `hierarchical:N` keep the tail and replace the middle with one summary message.

**Compaction is per tool, and only for tool results.** `compact` replaces a tool result older than the newest assistant turn with a reference derived from the call's own arguments: `read_file`, `list_files`, `http_fetch` and `search_knowledge` each have their own sentence; every other tool keeps its text. No `ToolCall` argument is compacted, because no tool at v0.5 carries an argument large enough to matter — adding that path now would be code without a caller. The newest turn's results stay whole: they are what the model is about to answer from.

**The summary is cached in context state.** A summary policy calls the summarizer once for the middle it is about to replace and stores the text and the covered item index in `context.state` (`context.summary`, `context.covered`). That is state, not an event: the log stays append-only and the next request is rebuilt from it plus this cache. A provider failure is returned rather than cached, so a failed summary never leaves a request believing a middle is covered; the returned `SummaryError` carries the attempt's spent usage, which is charged to the run even on failure. The summarizer model is `--context-model`, else `KENNEL_CONTEXT_MODEL`, else `[context] model`, default the chat model; a summary policy with `--replay` is a usage error, because replay fixes every provider response and the summarizer would need a call the fixture does not contain.

**The summarizer reads a preview, not the middle.** Each wire message the middle renders is capped before it is sent — 500 characters per message, 200 per `tool` result, with the trailing `…` counted inside the cap — while tool-call arguments are sent whole, mirroring the book's Listing 6.6. The cap is per item, not a total transcript budget, and chunking is not implemented: with `MAX_STEPS = 8` by default and tool observations capped at 64 KiB, the capped transcript is a few thousand tokens, so no caller exists — the same reasoning that keeps `ToolCall` arguments uncompacted.

**The projection is memoized.** `ContextOptimizer` caches one `Built` under the log length, the policy and the threshold, so a repeated step over an unchanged log or a second hook in the same step neither rebuilds nor re-summarizes. The key is the log length rather than the events themselves, which is sufficient because the loop asks for a new request only after the log has grown.

**The trace states what happened.** Every request prints `context: strategy=<name> applied=<true|false> kept=<n> dropped=<n> tokens_est=<n> threshold=<n>` and then `[trace] step=N event=provider.request messages=N`, both on stderr and both only under `--trace`. The estimate is the naive `chars/4` the rendered request gives; T-v05-02 replaces it with a pluggable per-message/per-tool estimator.

**A deliberate difference from the book.** The book's `hierarchical` is a token-threshold waterfall — compaction, then summarization, depending on size — and treats context management as a mode the agent enters. Kennel ships the task's definition instead: `hierarchical:N` is recent-N plus one summary of the middle, and `--context` names one explicit policy. The waterfall is not pending work; it is a different design this project did not adopt.

## Consequences

Positive:

- The log stays the only source of truth: the request is a pure function of the log, the policy, the threshold and the summary cache, so a failed projection loses nothing.
- The loop gains one seam rather than four strategies; a new policy, or a later hook such as memory injection, is another `BeforeLlm`, not another branch in `step`.
- A small run pays one estimate and no provider call, and `off` is the default.
- `kept + dropped` is comparable across strategies, so the trace answers "how much did this cost" without reading the request.
- The end-to-end replay run is keyless and deterministic, so the behavior is proven without a provider.

Negative:

- A summary costs one extra provider call on the first request that needs it, and that call is charged to the run.
- The memo key is the log length, not a content hash: a context mutated without appending would reuse a stale projection. The loop does not do that today.
- Compaction is a fixed table of four tools; a new large-result tool must be added to the reference table or its results are sent whole.
- A summary is lossy by construction: after the middle is replaced, the model reads the summarizer's text, not the original events, and the summarizer itself sees only the capped preview — a fact past the cap is invisible to it. There is no total transcript budget, so a pathologically long middle can still exceed the summarizer window.
- `--context` with `--replay` is refused for the two summary policies, so replay cannot exercise them end to end; their tests drive the summarizer through a scripted `Chat`.

## Rejected alternatives

- **A strategy enum inside `Agent::step`.** Rejected: it makes the loop know policy names and turns the request into something other than a function of the log.
- **Storing the projected request or a truncated log.** Rejected: a second history beside the event log is what resume would have to reconcile, and what was sent stops being derivable.
- **Applying the policy on every request regardless of size.** Rejected: a summary call and its cost on a two-message conversation buy nothing; the threshold is why `off` can be the default and still leave a way to force projection with `0`.
- **Automatic mode selection.** Rejected: the operator names one policy; a binary that silently changes strategy makes the trace's `strategy=` field describe a decision nobody made.
- **The book's hierarchical waterfall.** Rejected: it conflates compaction and summarization behind a token threshold, while the task defines `hierarchical:N` as recent-N plus summary; the simpler definition is the one implemented.
- **Compacting `ToolCall` arguments too.** Rejected: no tool at v0.5 carries a large argument, so the path would be untested code that guesses at a future tool's shape.
- **Summarizing the whole history including the first user turn.** Rejected: the original question is the one thing every request must still answer, so it is preserved verbatim.

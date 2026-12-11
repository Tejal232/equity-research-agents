# Architecture

Companion to `README.md`. This document is the implementation contract for
`src/equity_agents/`. All numbers are design targets, not measurements.

## 1. Control flow

```
POST /api/runs {ticker, mandate}
  -> Orchestrator.execute(run_id)
       1. fetch_facts      (tool: EDGAR companyfacts + submissions, disk-cached)
       2. compute_ratios   (tool: financial_math over fetched facts)
       3. retrieve_calls   (tool: earnings-call chunk retrieval, optional)
       4. fundamentals / risk / market notes   (3 agents, independent, ordered by topo sort)
       5. bull view, bear view                 (debate, round 1)
       6. bull rebuttal, bear rebuttal         (debate, round 2..N, early stop on CONSENSUS)
       7. fact_check                           (deterministic numeric audit, then LLM pass)
       8. draft_report                         (writer agent)
       9. approval gate                        (run status -> awaiting_approval; executor pauses)
      10. publish                             (only after human decision == approve)
```

`rejection` at step 9 stores the reviewer note in memory and re-enters the DAG at
step 5 (debate re-runs with the note appended), then 7-8-9 again. A run may be
restarted at any step because every step output is checkpointed.

## 2. State model

SQLite (`memory/store.py`) is the single source of truth; on AWS the same schema
maps 1:1 onto DynamoDB tables (`runs`, `steps`, `approvals`).

| Table | Key columns | Status values |
|---|---|---|
| runs | run_id, ticker, mandate, total_tokens, shadow_cost_usd | queued, running, awaiting_approval, rejected_revision, published, failed, budget_exceeded |
| steps | (run_id, step_id), attempt, output_json, error_json | pending, running, succeeded, failed, skipped, blocked |
| approvals | approval_id, run_id, step_id, kind, payload_json | pending, approved, rejected, expired |

Invariants enforced by the orchestrator:

1. A step executes only after all `depends_on` steps are `succeeded`.
2. A step output is written exactly once per attempt; retry increments `attempt`.
3. `publish` has the gate as a hard dependency; there is no code path from
   draft to published without an `approved` row.
4. Budget state lives in `BudgetGuard`, checked *before* every LLM call
   (reservation) and *after* (commit). A reservation that would cross the run
   ceiling transitions the run to `budget_exceeded` and raises.

## 3. Retry semantics

`RetryPolicy(attempts=3, base_delay_s=2, factor=2, max_delay_s=30,
retry_on=(TimeoutError, ConnectionError, TransientToolError, MalformedAgentOutput))`.
Non-retryable exceptions (BudgetExceeded, programming errors) abort the step.
Delays are applied by an injectable `sleep` callable so tests run instantly.
Attempt history and per-attempt latency land in trace spans as
`step.attempt`, `step.error` attributes.

## 4. Tracing schema (OTel-shaped, JSONL)

One file per run under `data/traces/<run_id>.jsonl`; one JSON object per span:

```json
{"trace_id": "...", "span_id": "...", "parent_span_id": "...",
 "name": "agent.fundamentals", "start_unix_ns": 0, "end_unix_ns": 0,
 "status": "ok|error", "attributes": {"agent": "fundamentals",
 "model": "qwen2.5:7b-instruct", "prompt_tokens": 0, "completion_tokens": 0,
 "shadow_cost_usd": 0.0, "attempt": 1, "tool_calls": ["edgar.companyfacts"]}}
```

Span hierarchy: `run` -> `step.<id>` -> (`llm.complete` | `tool.<name>`).
`GET /api/runs/{id}/trace` replays the file as a nested tree. The emitter is a
context manager (`tracing.span()`); it never raises into business logic.

## 5. Token budgets and shadow pricing

`BudgetGuard` holds `run_total_tokens` (TARGET default 150,000) and optional
`per_agent_tokens` caps. Before an LLM call it estimates
`prompt_tokens ~ len(text)//4` and reserves `estimate + max_tokens`;
if `used + reserved > ceiling` -> abort. After the call it commits the *actual*
counts reported by Ollama (`prompt_eval_count`, `eval_count`).
Shadow cost uses a configurable price table (per 1K tokens, OpenAI-style
mid-size-model pricing) so a $0 local run still reports a meaningful
"what this would have cost hosted" figure, stored per run and per span.

## 6. Memory design

- **Working memory**: step outputs of the current run (`steps` table), passed
  into agent prompts by the pipeline builder.
- **Episodic memory**: completed runs (`runs` + summary) — enables
  "what changed vs last quarter's note on this ticker".
- **Semantic memory**: `NumpyVectorIndex` over bge-small-en-v1.5 embeddings of
  tool-observed facts and earnings-call chunks; agents retrieve top-k by cosine.
  Index persists to `.npz`; upgrade path is sqlite-vec or pgvector, interface
  unchanged.

## 7. Tool layer

`ToolRegistry` stores `ToolDefinition(name, description, json-schema, fn)`.
`call()` validates arguments with jsonschema before execution — invalid model
tool-arguments are returned to the agent as a *correctable observation*, not a
crash, which is what makes retries productive. EDGAR client rules: declared
`User-Agent` with contact (SEC requirement), client-side throttle to 8 req/s,
on-disk cache keyed by (endpoint, cik, year) with 24h TTL, HTTP 403/429 mapped
to `TransientToolError`.

## 8. API surface

| Endpoint | Purpose |
|---|---|
| POST /api/runs | start a diligence run (202 + run_id) |
| GET /api/runs, /api/runs/{id} | status incl. tokens, shadow cost, retry counts |
| GET /api/runs/{id}/report | final markdown (404 until published) |
| GET /api/runs/{id}/trace | span tree |
| GET /api/approvals?status=pending | reviewer queue |
| POST /api/approvals/{id} {decision, note} | approve/reject; rejection resumes DAG |
| GET /healthz | liveness |

## 9. Hand-rolled vs framework — decision record

Chosen: no agent framework. Decision drivers: (a) the graded capabilities
(retries, budgets, HITL, tracing) are precisely what frameworks abstract away;
(a) the required control logic is ~600 LOC — less than the cost of configuring,
debugging, and defending a dependency; (c) resume/checkpoint semantics tie the
state machine directly to the store schema, which frameworks own instead of me.
Cost accepted: I own retries of edge cases (partial writes, orphan spans) that
mature libraries already solved. Revisit trigger: if the DAG grows dynamic
task-generation (planner emitting unknown step ids at runtime), evaluate
LangGraph then — with this spec as the migration test.

## 10. Deployment topology

Local (default, $0): `docker compose up` -> `api` (FastAPI, 8000) + `ollama`
(11434, model baked into a volume). AWS (demo control plane only): API Gateway
-> Lambda (thin handler over the same `create_app()`, WSGI/ASGI-limited to
request handling) -> DynamoDB; traces to CloudWatch Logs; the LLM stays on the
laptop (dev tunnel) or the demo runs fully local with static report exports.
Free-tier ceilings and the g5.xlarge / Bedrock upgrade path are in README
"Deployment design".

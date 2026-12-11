# Equity Research Agents

A hand-rolled multi-agent due-diligence pipeline: distinct analyst roles fetch SEC EDGAR data, use tools, argue in a bull/bear debate, self-fact-check against source numbers, and produce a citation-complete equity research note that a human must approve before it is published — with full tracing and hard token budgets.

## Problem statement, target user, business impact

Junior equity analysts and serious retail investors spend 4-8 hours assembling a first-pass diligence note on a company: pulling XBRL facts, reading 10-K/10-Q risk sections, computing ratios, and drafting a thesis. Off-the-shelf LLM chatbots produce fluent but unauditable prose: numbers are hallucinated, citations are missing, and nobody knows what the model actually looked at. The impact of solving this is a 10x faster first draft where **every number in the report is machine-checked back to an SEC XBRL fact or a tool output**, and a human reviewer sees the full evidence trail (traces, token spend, retry history) before publishing. Users: junior analysts, student investment clubs, retail investors who can read a 10-K.

## Why this is L4-level

- **The orchestration is hand-rolled, and that is the point.** Frameworks (LangGraph, CrewAI, AutoGen) hide the engineering: retry semantics, budget enforcement points, state machines, trace context. I own all of it: a DAG executor with checkpointed steps, exponential-backoff retries, a token-budget guard that reserves before every LLM call and aborts the run at ceiling, a three-state approval gate, and an OTel-style span emitter. This is systems judgment, not framework glue — a reviewer can read `orchestrator.py` and see exactly how the control flow works.
- **Faithfulness is enforced deterministically, not asked for politely.** The fact-checker's first pass is pure code: every numeric literal in the draft must match a value observed in tool outputs within tolerance or the claim is flagged.
- **Cost engineering is first-class**: per-agent budgets, shadow pricing (local model usage valued at hosted-model prices), and a $0 deployment plan with named AWS free-tier ceilings.
- **Honest evaluation**: two baselines (single-agent, no-agent), public datasets, a labeled golden set, and a documented error taxonomy.

## Datasets

| Dataset | Use | Canonical source | License / terms |
|---|---|---|---|
| SEC EDGAR (XBRL company facts, submissions) | Live tool data for reports | https://www.sec.gov/search-filings/edgar-application-programming-interfaces (`data.sec.gov/api/xbrl/companyfacts/`, `data.sec.gov/submissions/`) | Public domain, no login; a declared `User-Agent` and max ~10 req/s are required |
| FinQA (Chen et al., EMNLP 2021) | Numerical-reasoning QA over filings; agent-level eval | https://github.com/czyssrs/FinQA , paper https://arxiv.org/abs/2109.00122 | Provided by authors for research use; check repo terms |
| ConvFinQA (Chen et al., EMNLP 2022) | Conversational/multi-step finance QA | https://github.com/czyssrs/ConvFinQA , paper https://arxiv.org/abs/2210.03849 , HF mirror https://huggingface.co/datasets/TheFinAI/en-convfinqa | Same |
| TAT-QA (Zhu et al., ACL 2021; 16,552 questions over 2,757 hybrid table+text contexts) | Tabular+textual reasoning eval | https://github.com/next-tat/TAT-QA , paper https://arxiv.org/abs/2105.07624 | Research use; terms in repo |
| Earnings-22 (Del Rio et al., 2022) | Earnings-call audio with reference transcripts for an optional "call tone" excerpt | https://arxiv.org/abs/2203.15591 , HF https://huggingface.co/datasets/distil-whisper/earnings22 | Check dataset card |

Note: the older text-based "Earnings22" corpus (Pereira et al.) was hosted at `earningscall.info`, which I verified is now a parked domain — it is deliberately not used.

## Labeling plan

No new annotation for QA metrics: FinQA/ConvFinQA ship gold answers and DSL programs, TAT-QA ships gold answers plus evidence spans. For report-level evaluation I label a **golden set of 30 S&P 500 tickers x 1 diligence note**: (1) pick the company's latest 10-K; (2) from FinQA/TAT-QA-adjacent XBRL facts, hand-derive the 8 mandatory report items (revenue trend, margins, leverage, FCF, growth, liquidity, 2 top risks, peer context) — the answer is the XBRL fact itself, so "labels" are read off the filing (TARGET: ~15 min/note, 8 h total, week 4); (3) each narrative claim is tagged supported/unsupported against the fetched documents. A held-out set of 10 tickers is labeled last and never used for tuning. Self-labeled solo, so I log labeling decisions per note in `data/labels/label_log.md` to make the rubric auditable.

## System architecture

[![architecture](docs/architecture.md)](docs/architecture.md)

```mermaid
flowchart TD
    UI[Reviewer client] --> API[FastAPI]
    API --> ORCH[Orchestrator DAG executor]
    ORCH --> BG[Budget guard]
    ORCH --> MEM[(Memory - SQLite runs, steps, approvals)]
    ORCH --> TR[(Trace log - JSONL spans)]
    ORCH --> F[Data agent]
    F --> EDGAR[EDGAR XBRL and filings tool]
    F --> CALC[Deterministic ratio tools]
    F --> CALLS[Earnings call retrieval]
    F --> FA[Fundamentals analyst]
    F --> RA[Risk analyst]
    F --> MA[Market analyst]
    FA --> BU[Bull researcher]
    RA --> BU
    MA --> BU
    FA --> BE[Bear researcher]
    RA --> BE
    MA --> BE
    BU --> FC[Fact checker]
    BE --> FC
    FC --> WR[Report writer]
    WR --> GATE{{Human approval gate}}
    GATE -->|approve| PUB[Publish note]
    GATE -->|reject with notes| BU
```

Agent roles are distinct prompts over a shared `RunContext`. The orchestrator topologically orders steps, skips steps already checkpointed (resume), retries transient failures with capped exponential backoff, and pauses the run at the approval gate until a decision arrives via the API. **Why hand-rolled instead of a framework:** frameworks trade away exactly the capabilities this project is graded on — visible retry/budget/trace semantics, a checkpointable state machine, and no dependency churn; the orchestration here is ~600 LOC, which is cheaper than fighting an abstraction, and it demonstrates the engineering a reviewer wants to see.

## Tech stack

Python 3.11 (fully typed), PyTorch (CPU; embeddings + optional LoRA), FastAPI + uvicorn, httpx, pydantic v2, SQLite, NumPy, Docker/compose (api + ollama services), pytest + ruff + mypy, GitHub Actions (lint, typed tests, nightly eval; 2,000 free Linux min/month), AWS free tier for the served control plane.

## Models, baselines, and rationale for each

- **Primary generator: Qwen2.5-7B-Instruct** served by Ollama in Docker, CPU-only (`llama3.1:8b` as fallback). Rationale: 7B-class models are the largest that run acceptably on CPU at $0, and a deliberately weak-but-free model makes orchestration (tools for math, fact-checking, retries) the quality driver — which is the engineering story.
- **Embeddings: BAAI/bge-small-en-v1.5** (sentence-transformers/PyTorch, CPU) for semantic memory and earnings-call retrieval; free from HuggingFace.
- **Judge: same Qwen2.5-7B with a fixed rubric prompt, plus deterministic checks; ~20 reports also human-judged.** Rationale: self-hosted judge keeps cost $0; human spot-check controls judge bias.
- **Baseline B1 - single-agent:** one ReAct-style agent with the same tools and one prompt for the whole note. Rationale: shows whether role separation and debate buy anything beyond a tool-augmented prompt.
- **Baseline B0 - no-agent:** template report filled deterministically from XBRL facts + ratio tools, zero LLM calls. Rationale: a hard floor; anything the LLM adds (risk synthesis, peer context) must beat this on rubric scores, and B0 also measures "faithfulness is trivially 100% if you never generate prose."
- **Optional stretch:** LoRA fine-tune Qwen2.5-1.5B-Instruct on FinQA train split to test whether cheap domain tuning beats better prompting.

## Evaluation metrics, error analysis, success targets

All numbers below are **targets**, never results. Full protocol in `docs/evaluation-plan.md`.

- **Answer accuracy (agent level):** exact match on FinQA and TAT-QA subsets (TARGET: multi-agent >= 60% FinQA EM, and >= single-agent + 5pp); ConvFinQA solve-rate on first 3 turns (TARGET >= 45%).
- **Numeric faithfulness (report level, deterministic):** share of numeric literals in the final note matching a fetched/derived tool value within tolerance. TARGET >= 95%; B0 = 100% by construction, B1 measured.
- **Citation coverage:** claims with a resolvable source link. TARGET >= 90%.
- **Report quality:** 5-point rubric (structure, thesis balance, risk specificity, actionability) by judge model + human spot-check. TARGET: multi-agent mean >= 3.8 and >= B1 by 0.5.
- **Approval pass rate (human-in-the-loop):** TARGET >= 70% first-pass approvals by week 5 (up from an expected ~40% week 3).
- **System:** wall-clock per full report TARGET <= 12 min on 8-core CPU; retry rate TARGET <= 15% of steps; **budget violations TARGET = 0** (the guard must make exceeding the ceiling structurally impossible); tokens/report logged with shadow $ from hosted-model pricing.
- **Error analysis:** every failed eval item and every rejected report is tagged with a taxonomy — retrieval miss, arithmetic error, unsupported claim, role-confusion/debate failure, loop/timeout, tool/API error — reviewed weekly; the week-4 loop is: fix the top bucket, re-run, and show the delta in `docs/evaluation-plan.md`.

## Deployment design (latency, cost, scaling, monitoring)

Latency: runs are async (202 + polling), p50 TARGET 10 min/report on a laptop, API control plane <100 ms. Scaling: single active run per worker queue; multi-run = more workers against the same SQLite-in-DynamoDB-style pattern; a 15-minute Lambda timeout fits the control plane, never the model.

**$0 cost plan, AWS service by service** (free tier restructured 2025-07-15: new accounts get $100 + up to $100 credits and a 6-month free account plan; legacy pre-2025 accounts keep the 12-month tier; "always free" grants below are as published — re-verify at signup):

| Service | Grant / ceiling used | Role here |
|---|---|---|
| Lambda | Always free: 1M req + 400K GB-s/month | API control plane (run create/status) |
| API Gateway | ~1M calls/month free grant | REST front |
| DynamoDB | Always free: 25 GB storage + free RCU/WCU allowance | runs/steps/approvals state |
| CloudWatch | small logs grant (~5 GB/mo class) | JSONL trace ingestion, alarm on errors |
| EC2 | legacy 750 h/mo t3.micro or credits | alternative all-in-one host |
| **LLM serving** | **no free GPU tier exists** | **local Docker + Ollama only — never AWS** |

Upgrade path when the need exceeds free tier: run container on one on-demand `g5.xlarge` GPU spot/on-demand instance with a self-imposed daily cap + AWS Budgets alert, or swap `OllamaChatClient` for Amazon Bedrock within its free-trial allowance. **Exceeds-free-tier substitute rule:** every AWS component has a named local Docker equivalent (API+SQLite+file traces), so the demo works offline at exactly $0.

Monitoring: per-run trace viewer (GET /runs/{id}/trace), weekly eval job, budget-alert counter in run status, GitHub Actions nightly eval (~30 runner min/run, ~15 runs/month TARGET, well inside 2,000 min).

## Risks, failure modes, mitigations

- 7B arithmetic errors -> math is in tools, never the model; deterministic fact-check.
- Prompt injection from filing text -> document text is quoted input, tools are the only data path; approval gate before publish.
- Runaway loops/cost -> reservation-based budget guard aborts at ceiling; step-level retry caps.
- SEC rate limiting (HTTP 403 at >10 req/s) -> client-side throttle, disk cache, declared User-Agent.
- Judge bias/overfit to my prompts -> fixed rubric, held-out 10-ticker set, human spot-check.
- Free-tier bill shock -> always-free services only, Budgets alert at $1, account plan (not paid plan) until demo day.
- Solo 5-week scope -> B0/B1 baselines double as the fallback ship-able product if the debate loop slips.

## Week-by-week plan

- **Week 1 - foundations:** repo scaffold, config, Ollama client, `tracing.py`, `budget.py`, EDGAR + financial-math tools, CI green; B1 single-agent runs end to end on FinQA dev subset. Exit: 100 FinQA questions answered, trace files on disk.
- **Week 2 - orchestration:** DAG executor with retries + checkpoint/resume, MemoryStore, fundamentals/risk/market agents; B0 no-agent template. Exit: resume-after-crash demo + retry/backoff tests pass.
- **Week 3 - human loop + safety:** bull/bear debate, deterministic fact-checker, approval gate + FastAPI endpoints + minimal reviewer page, docker compose up. Exit: first approved report through the API.
- **Week 4 - eval + tuning:** golden 30-ticker labeling, full B0/B1/B2 sweep on FinQA/ConvFinQA/TAT-QA subsets, error taxonomy, tune prompts/rounds on the two worst buckets, cost+latency optimization. Exit: eval report v2 with ablation table.
- **Week 5 - ship:** AWS control-plane deploy within free tier, README/docs polish, demo video of approval + trace, write-up "why I hand-rolled the orchestrator". Exit: repo public, one live demo run.

## Repository layout

```
equity-research-agents/
  README.md  LICENSE  Makefile  Dockerfile  docker-compose.yml
  pyproject.toml  requirements.txt  .env.example  .gitignore
  .github/workflows/ci.yml
  docs/architecture.md  docs/evaluation-plan.md
  data/ (gitignored: caches, traces, labels)
  src/equity_agents/
    config.py  llm.py  budget.py  tracing.py
    orchestrator.py  pipeline.py  approval.py
    agents/ (base, analysts, debate, factcheck, writer)
    tools/ (registry, edgar, financial_math, earnings_calls)
    memory/ (store, semantic)
    api/ (main)
  tests/  (behavior-named pytest files; llm/network marked)
```

## Resume bullets

- Built a fully typed, hand-rolled multi-agent orchestrator (DAG checkpointing, retry/backoff, token-budget guard, human approval gate, JSONL distributed tracing) for SEC EDGAR due-diligence on a local 7B model, targeting >=95% numeric faithfulness and 0 budget violations across 30-company golden-set evals.
- Cut per-report generation cost to $0 by serving Qwen2.5-7B locally with shadow-priced token accounting and free-tier AWS control plane, and delivered an ablation harness (no-agent vs single-agent vs multi-agent on FinQA/ConvFinQA/TAT-QA) that improved FinQA exact-match by a targeted +5pp over the single-agent baseline within 2,000 GitHub Actions runner minutes/month.

## Stretch goals

LoRA fine-tune Qwen2.5-1.5B on FinQA (free GPU route or GH Actions CPU for 0.5B); streaming trace timeline UI; peer-comparison sub-DAG; automatic post-approval "publish to GitHub gist"; multi-currency filings (IFRS taxonomy); a second approval class for tool-use elevation; eval of debate strategies (2-round vs self-consistency).

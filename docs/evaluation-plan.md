# Evaluation plan

Every number in this document is a **TARGET** to be filled by the harness in
`src/equity_agents/eval` (week 2+) and recorded in `data/eval/`. No result is
reported until produced by `make eval`. Protocol version: 0.1.

## 1. Datasets and slices

| Suite | Slice used | Why |
|---|---|---|
| FinQA | full test split (TARGET sample 300 for wall-clock budget) | numerical reasoning over real filing text; gold answer + DSL program |
| ConvFinQA | first 3 turns of each conversation, 200 conversations (TARGET) | multi-step, conversational state — closest proxy to the agent loop |
| TAT-QA | test subset, 300 questions (TARGET) | hybrid table+text, evidence spans for retrieval checks |
| Golden report set | 30 S&P 500 companies, 10 held out | end-to-end report quality; labels read off XBRL facts (see README labeling plan) |
| Live EDGAR | 3 demo tickers (AAPL, MSFT, JNJ) | deployment demo data; public domain |

Metrics follow each dataset's official definitions: exact match (EM) for
FinQA/TAT-QA answers, turn-level EM for ConvFinQA, and the labeled rubric for
reports. Splits and sample ids are pinned in `data/eval/slices.json` so runs
are comparable week over week.

## 2. Systems under test

- **B0 no-agent**: template + XBRL + ratio tools, zero LLM. Faithfulness is
  100% by construction (there is no free generation); measured to expose how
  much prose quality LLMs actually add.
- **B1 single-agent**: one ReAct loop, same tools, same total token ceiling.
- **B2 multi-agent (ours)**: full DAG with debate, fact-check, gate.
- Ablations of B2: no-debate, no-factcheck, no-memory, 3B model instead of 7B.

## 3. Headline metrics and targets

| Metric | Definition | B1 target | B2 target |
|---|---|---|---|
| FinQA EM | exact answer match | >= 55% | >= 60% (+5pp over B1) |
| ConvFinQA turn EM | turns 1-3 mean | >= 40% | >= 45% |
| TAT-QA EM / evidence F1 | answer / span overlap | >= 35% / 0.40 | >= 40% / 0.50 |
| Numeric faithfulness | numeric literals in report traceable to tool output (rel 0.5% or abs 0.01 tolerance) | measure | >= 95% |
| Citation coverage | claims with resolvable source / total claims | measure | >= 90% |
| Rubric score | 5-point judge rubric, human-checked on 20 | >= 3.3 | >= 3.8 |
| First-pass approval rate | approved / gate reached (own reviews, logged) | — | >= 70% by wk 5 |
| Tokens / report | sum(prompt+completion) | <= 90K | <= 150K (ceiling) |
| p50 wall-clock | run API-accept to awaiting_approval | <= 6 min | <= 12 min |
| Retry rate | retried steps / total steps | <= 20% | <= 15% |
| Budget violations | runs exceeding ceiling | 0 | 0 (guard makes >ceiling structurally impossible) |

## 4. Judge configuration

Single rubric prompt (structure, thesis balance, risk specificity, actionability,
citation honesty), temperature 0, forced JSON. Mitigations for self-preference:
judge model identical across all systems; 20 golden reports double-scored by a
human; report-level and metric-level claims in the README must cite harness
outputs, never judge scores alone.

## 5. Error analysis protocol

Each failed eval item and each rejected report gets exactly one primary tag:
`retrieval_miss | arithmetic | unsupported_claim | role_confusion |
loop_or_timeout | tool_api_error | rubric_gap`. Weekly triage (week 4 loop):
count buckets -> pick worst -> change one mechanism -> re-run pinned slices ->
append a dated row to `docs/evaluation-plan.md` "Results log" table below.

## 6. Results log

| Date | System | Slice | Metric | Value (TARGET baseline row) | Notes |
|---|---|---|---|---|---|
| wk2 | B1 | finqa-300 | EM | TBD (target >= 55%) | first baseline |
| wk4 | B2 | finqa-300 | EM | TBD (target >= 60%) | after tuning |
| wk4 | B2 | golden-20 | faithfulness | TBD (target >= 95%) | deterministic checker |
| wk5 | B2 | golden-10 held-out | rubric | TBD (target >= 3.8) | human-checked subset |

## 7. Statistical honesty

n is small by design (solo, 5 weeks, CPU inference): report binomial 95% CIs
next to every EM figure, never compare systems on <100 items, and freeze slices
before tuning. Held-out golden tickers are labeled after all prompt tuning.

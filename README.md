# FinAgent

A multi-agent financial research assistant. Three agents (**Planner**,
**Analyst** and **Critic**) answer a research question from live financial
news. An independent NLI model checks every claim against the source it
cites before the Critic reviews it.

The orchestration is hand-rolled (no LangGraph, CrewAI or AutoGen), so every
step of the control flow is explicit.

![FinAgent reasoning trace: plan, sources per sub-task, and claims marked supported by the verifier](docs/screenshot.png)

*Demo mode, replaying a real saved run (unedited).*

## How it works

```
question → Planner → for each sub-task:
                       Analyst (cites RSS snippets)
                       → NLI groundedness check (local model, no LLM)
                       → Critic (approve / revise, max N revisions)
         → answer
```

- **Planner** splits the question into 2–5 researchable sub-tasks.
- **Analyst** answers each sub-task using only the news snippets it is
  given, and must cite a snippet for every claim.
- **Groundedness verifier** runs a DeBERTa NLI model on each claim against
  its cited snippet (title + body) and flags any claim the snippet doesn't
  entail.
- **Critic** reviews the analysis together with the verifier's flags, and
  either approves it or sends it back for revision.

## Key design decisions

- **Hand-rolled loop** (`orchestration/loop.py`). The flow is simple
  enough that a framework would only add indirection.
- **Forced function calling.** Every Gemini call must return one
  schema-validated function call, so no prose is ever parsed.
- **Verifier separate from the Critic.** A deterministic, non-LLM check is
  stronger evidence than an LLM grading its own output, and it can be
  tested in isolation.
- **Shared mutable context.** State is passed between agents as one object.
  Events are a separate channel for observability and streaming.
- **Fail open, loudly.** A dead RSS feed is skipped with a stderr warning.
  Stub data is never substituted, so with no relevant news the Analyst says
  so.
- **FinBERT sentiment** is scored once per snippet at ingestion. The
  Analyst treats it as the article's tone, never as a fact to cite.
- **Revision cap.** After `FINAGENT_MAX_REVISIONS` (default 2) the latest
  output is accepted, which keeps cost and latency predictable.

The full reasoning behind each choice is in the docstring of the module that
implements it.

## Project layout

```
finagent/
  agents/          Planner, Analyst, Critic (one Gemini call each)
  orchestration/   Shared context, event schema, the loop
  data/            RSS ingestion, ranking, company table (stub source for tests)
  verification/    NLI model + groundedness verifier
  analysis/        FinBERT sentiment
  evals/           Fixture loading, rule-based graders, record/replay
  api/             FastAPI app (SSE streaming), Trace format, static page
  config.py        Model name, API key, revision cap
scripts/           run_research, run_evals, record_evals, snapshot_corpus,
                   save_demo_trace
evals/             Frozen fixtures + committed Critic/Planner recordings
tests/             pytest suite (runs in CI with no API key)
```

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env                 # add GEMINI_API_KEY
```

Get a key at https://aistudio.google.com/apikey. The model is pinned to
`gemini-3.5-flash-lite` (`config.GEMINI_MODEL`), whose free-tier daily quota
holds up for repeated runs. A `429 RESOURCE_EXHAUSTED` error that mentions
`PerDay` means the daily quota is used up.

## Running

```bash
python scripts/run_research.py "Why are AI data center buildouts accelerating?"   # CLI
uvicorn finagent.api.main:app --reload                                            # web UI: http://localhost:8000
```

The page shows one run's reasoning trace: the plan, the sources each
sub-task retrieved, the final note with every claim marked supported or
flagged by the verifier (citations jump to their source), and the Critic's
verdict. Progress events stream live over SSE, and the stream ends with one
`trace` event holding the whole run (`finagent/api/trace.py`).

**Demo mode** (the Demo button, or http://localhost:8000/?demo=1) replays
`finagent/api/static/demo_trace.json` with no API key. That file is a real
run saved unedited by `python scripts/save_demo_trace.py "<question>"`
on 2026-12-01. In that run every claim happened to pass the verifier.

## Tests and evals

```bash
pytest -v                              # unit tests + eval gates, no API key needed
python scripts/run_evals.py -v         # full eval report
python scripts/record_evals.py         # re-record Critic/Planner (needs API key)
```

- **Rule-based grading** against hand-labeled fixtures built from a frozen
  RSS snapshot. No LLM acts as judge.
- **Record/replay.** The Critic and Planner run locally and their outputs
  are committed. CI re-grades those recordings. A recording goes stale, and
  CI says "re-record", if the agent's prompt, the model, or the verifier's
  logic changes.
- **Pinned** library versions and Hub model revisions, so nothing outside
  the repo can shift the results.

Current results (28 labeled claims, 5 cases, 3 planning questions):

| Component | Result |
|---|---|
| Verifier | 100% precision, 100% recall (precision was 83% before it checked snippet titles) |
| Critic | 5/5 correct verdicts, 10/10 unsupported claims caught, 0/18 false alarms |
| Planner | 9/9 expected topics covered, 7/8 sub-tasks answerable from the corpus (5/8 before ranking matched whole content words) |

The pass marks in `tests/test_evals.py` sit just under these numbers, so CI
fails if quality regresses.

## Known limitations

- Ranking (`rss_source.rank()`) counts shared whole words, ignoring
  stopwords. It isn't semantic search, so a synonym ("chipmaker" vs
  "semiconductor") won't match. A question that names a company only
  gets articles mentioning it, but only for companies in the
  `data/companies.py` table.
- The NLI model can miss heavily paraphrased claims. The eval set is small,
  so a perfect score here doesn't mean the verifier is solved.
- General headline feeds often have nothing on narrow sub-tasks. When that
  happens, the Analyst reports that it has no data.
- The Critic can approve a sub-task even when the verifier flagged one of its
  claims as a contradiction (seen in a live Tesla run on 2026-12-01), so a
  flag is shown to the reader but doesn't force a revision.
- The trace shows only each sub-task's final attempt. Earlier revisions
  appear only as a count.

## Next steps

- **Merged final note.** The final answer is currently the sub-task notes
  in plan order. A synthesis step would merge them into one note, which needs
  its own Gemini call and eval recording.

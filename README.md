# FinAgent

A multi-agent financial research assistant. Given a research question, three
coordinating agents — **Planner**, **Analyst**, **Critic** — produce a
grounded, structured answer, with a custom NLI-based verification layer
(Phase 2+) checking that every claim the Analyst makes is actually supported
by the data it retrieved.

Orchestration between agents is hand-rolled (no LangGraph/CrewAI/AutoGen) so
every part of the control flow is explicit and easy to reason about.

## Status: Phase 6 complete (pending commit)

Agent skeleton, hand-rolled orchestration loop, NLI-based groundedness
verification between the Analyst and Critic, real financial news ingestion
from RSS feeds, FinBERT sentiment scoring on that ingested news, and the
FastAPI backend now streams every orchestration event live over SSE instead
of blocking on one big JSON response. Phase 6 adds a rule-based eval harness
over frozen fixtures and a GitHub Actions CI that runs it without an API key.

A FastAPI backend and static frontend were added ahead of Phase 7's "real"
frontend so the pipeline could be demoed in a browser instead of a terminal.
As of Phase 5 the backend streams live, matching the plan; the frontend
itself is still intentionally simple (vanilla HTML/JS, no framework) — see
"Frontend / API" below for what it is and isn't.

## Architecture

```
finagent/
  agents/           Planner, Analyst, Critic — each a thin wrapper around
                     one Gemini call, forced to respond via a single
                     structured function call (no prose parsing).
  orchestration/
    context.py       ResearchContext — shared mutable state threaded through
                      the loop (plan, analyst outputs, critic reviews).
    events.py         Event schema + EventEmitter. Every step emits a
                       structured event; the CLI prints them, the API (Phase
                       5) streams the same events over SSE - same schema,
                       different sink.
    loop.py           The orchestration loop itself: Planner -> Analyst ->
                       Critic -> (revise up to N times) -> next task.
  data/
    stub_source.py    Placeholder "financial news" source (4 fixed fake
                       articles). Still used by `tests/test_groundedness.py`
                       for a deterministic, network-free check of the
                       verifier; no longer wired into the live pipeline.
    rss_source.py     Phase 3's real data source: pulls recent headlines from
                       a fixed set of financial RSS feeds (CNBC, MarketWatch,
                       Yahoo Finance, Investing.com) and ranks them against
                       the query by keyword overlap, same as the stub. Same
                       `fetch(query, limit) -> list[DataSnippet]` signature,
                       so Analyst/orchestration code didn't change at all.
  verification/
    nli.py             Local NLI model wrapper (entailment/neutral/
                        contradiction between a source snippet and a claim).
    groundedness.py     Runs NLI over every Analyst claim against the
                        snippet(s) it cites; flags claims not clearly
                        entailed. Non-LLM, deterministic, testable in
                        isolation.
  analysis/
    finbert.py          Local FinBERT sentiment classifier (positive/
                        negative/neutral). Same shape as verification/nli.py:
                        standalone, non-LLM, loaded once per process.
  api/
    main.py            FastAPI app. POST /api/research streams the
                       orchestration event trace live as SSE (Phase 5).
    static/index.html   Single-page vanilla HTML/JS frontend that consumes
                        the SSE stream and renders results once it ends.
  config.py           Env-based settings (API key, model, revision cap).
  evals/
    fixtures.py         Loads the frozen eval fixtures into pipeline types.
    graders.py          Pure, rule-based graders (verifier, Critic, Planner).
    recordings.py       Record/replay storage + prompt fingerprints for the
                        LLM-backed evals.
scripts/
  run_research.py     CLI entry point — runs one research question and
                       prints the full event trace + final answer.
  run_evals.py        Grades everything and prints the eval report.
  record_evals.py     Runs the real Critic/Planner on the fixtures (needs
                       GEMINI_API_KEY) and commits their outputs.
  snapshot_corpus.py  Freezes the live RSS feeds into the eval corpus.
evals/
  fixtures/           corpus.json (frozen RSS snapshot), claim_cases.json
                       (hand-labeled claims), plan_cases.json.
  recordings/         Committed Critic/Planner outputs that CI re-grades.
```

### Design decisions

**State passing: shared mutable context, not an immutable event chain.**
A single `ResearchContext` object accumulates the plan, analyst outputs, and
critic reviews as the loop runs, and is passed by reference. Agents read
`context.analyst_outputs` / `context.latest_review_for(task_id)` directly
instead of replaying an event log to reconstruct state. The event log in
`events.py` still exists, but it's a side channel for observability/streaming,
not the mechanism agents use to see prior state — that keeps the two concerns
(what agents need to function vs. what the UI needs to display) decoupled.

**Structured output via forced function calling, not prompt-and-parse.**
Every agent call sets Gemini's `function_calling_config` to `mode=ANY` with
`allowed_function_names` restricted to one function, so the model *must*
respond with a single, schema-validated function call. This eliminates
brittle "parse JSON out of prose" logic entirely. Gemini accepts plain JSON
Schema dicts via `parameters_json_schema`, so no proprietary schema dialect
had to be introduced.

**Revision loop: fixed cap, then force-accept.**
`FINAGENT_MAX_REVISIONS` (default 2) bounds how many times the Critic can
send a sub-task's analysis back to the Analyst. After the cap is hit, the
loop accepts the latest Analyst output regardless of verdict and moves on —
chosen for predictable cost/latency over a "fail loudly" alternative, since a
partially-caveated answer is more useful to a user than no answer.

**Event schema.** Every step emits one of: `research_started`,
`planner_done`, `analyst_step_started`, `analyst_step_done`,
`critic_review`, `revision_requested`, `research_completed` (plus
`verification_done`, reserved for Phase 2). Each event is `{type, data,
timestamp}` and JSON-serializable by construction — this is the exact shape
Phase 5 will push over SSE, so nothing about the event schema needs to change
when streaming is added, only the sink (`print_sink` -> an SSE queue sink).

**LLM provider: Gemini (`google-genai`), not Anthropic.** Originally built
against the Anthropic API; switched to Gemini because that's the API key
available for this project. The provider is isolated entirely inside
`agents/base.py::BaseAgent._call_tool` — swapping providers again means
changing one file, not the three agent classes, since they only ever call
`self._call_tool(...)` with a JSON Schema. The model is pinned to
`gemini-3.5-flash-lite` by a single constant, `config.GEMINI_MODEL`. It's a
fixed name rather than a `-latest` alias or an env override because the Phase
6 eval recordings are only valid for the exact model that produced them (see
"A note on free-tier quotas" below for why a Flash-Lite model).

**Groundedness verification: a separate NLI step, not something inside the
Critic.** `finagent/orchestration/loop.py` calls
`verification.groundedness.verify(output)` right after the Analyst runs and
before the Critic does. It runs local NLI (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`,
via `transformers`) between each claim and the snippet(s) it cites, and flags
any claim not clearly *entailed* (neutral, contradicted, or citing nothing at
all counts as unsupported). The result is hard evidence handed to the Critic
as part of its prompt, not something the Critic has to notice on its own.
This was chosen over folding the check into the Critic's own call because it
keeps the verifier deterministic, non-LLM, and unit-testable in isolation
(`tests/test_groundedness.py` exercises it with zero Gemini calls) — and
because "the LLM grades its own homework" is a weaker groundedness signal
than an independent classifier the LLM then has to explain away.

### Phase 3: RSS ingestion

**Fixed feed list, not search.** `rss_source.py` pulls the latest ~20 items
from each of four general financial-news RSS feeds (CNBC, MarketWatch, Yahoo
Finance, Investing.com) — none of which support server-side query search —
then ranks the combined pool against the query by keyword overlap, exactly
like the Phase 1 stub did. The upgrade from Phase 1 isn't smarter ranking,
it's that the pool being ranked is real, current news instead of four fixed
fake articles. Feed URLs are hardcoded rather than env-configurable: there's
no deployer-side reason to swap them, so adding config surface here would be
unearned complexity.

**Fails open to an empty list, not to the stub.** If a feed is down, slow, or
malformed, it's logged and skipped — one bad feed doesn't sink a research
run. If every feed fails, or nothing in the combined pool overlaps the query
at all, `fetch()` returns `[]` rather than quietly substituting stub data.
This was a deliberate choice over "fall back to stub so there's always an
answer": a demo silently showing fabricated articles as if they were live
data is worse than the Analyst honestly reporting it has no relevant source
data for that sub-task (which is what happens in practice — see the example
below). `tests/test_groundedness.py` still imports `stub_source` directly for
its own deterministic, network-free assertions; the stub itself is otherwise
unused now.

**Short in-process cache, no persistence.** One research question fans out
into several Analyst sub-tasks, each calling `fetch()` independently within
seconds of each other. A feed-URL-keyed, 10-minute TTL in-memory cache avoids
re-downloading the same four feeds multiple times per run, without needing
any external cache (Redis, disk, etc.) for what is still a single-process
demo app.

**Observed effect on output quality.** General headline feeds don't always
cover a narrow sub-task (e.g. a Planner-generated "OPEC+ supply dynamics"
task may have zero matching live headlines on a given day). In that case the
Analyst correctly reports it has no relevant data rather than inventing a
claim, the groundedness verifier has nothing ungrounded to catch, and the
Critic approves the honest non-answer. This is real behavior, not a
hypothetical — it's a decent interview example of the pipeline doing the
right thing specifically *because* the Analyst is barred from using
knowledge outside the retrieved snippets.

**Known rough edge, not fixed in Phase 3.** The NLI model sometimes verdicts
a clearly-supported claim as `neutral` (flagged) when the Analyst paraphrases
the source heavily, since DeBERTa-MNLI's entailment judgment is sensitive to
surface wording, not just meaning. The Critic sees both the verdict and the
underlying snippet text, and in testing correctly overrides a spurious
`neutral` flag when the source obviously supports the claim — but this is the
verifier being a noisy signal the Critic weighs, not a guarantee. Worth
knowing for Phase 6's eval harness (groundedness *verifier* accuracy vs.
*pipeline* accuracy are different numbers).

### Phase 4: FinBERT sentiment scoring

**Scored at the source, not lazily at the point of use.** `rss_source.fetch()`
runs every snippet's title+text through FinBERT once, right when it's parsed,
and stores the result on `DataSnippet.sentiment` (a new optional field —
`None` for sources that don't score it, namely `stub_source`). The
alternative — scoring on-demand wherever a snippet is read — was rejected
because it would mean every consumer of `DataSnippet` needs to know sentiment
scoring exists and remember to call it; scoring at the source means
`sentiment` is just always populated for anything that came from a live feed,
with no second call for a consumer to forget.

**Sentiment is a labeled model output, not freeform text.** `SentimentScore`
(`label`: positive/negative/neutral, `score`: softmax confidence) is a small
dataclass, not a prose description — exactly like NLI's `verdict`/`score`
shape in Phase 2. This keeps it structured signal the Analyst's prompt can
present compactly (`[sentiment: negative 0.95]`) rather than another block of
text to parse.

**The Analyst is told, explicitly, that sentiment describes tone, not fact.**
FinBERT's output is scoring how an article is *written*, not asserting
anything that happened — "oil prices fell" being tagged `negative` doesn't
mean the fall is disputed, it means the article reads negatively. The
Analyst's system prompt says this directly: sentiment is secondary signal for
sub-tasks about market mood/outlook, never something to cite as a claim or
repeat as if it were a fact from the article. This boundary matters for
Phase 2's groundedness verifier too — a claim like "sentiment is negative" has
nothing in the article text to be NLI-entailed against, so letting the
Analyst state sentiment as a claim would produce a false hallucination flag
on something that's actually true, just not text-grounded in the normal
sense.

**Model choice: ProsusAI/finbert, not a general sentiment model.** Financial
language doesn't carry ordinary-English sentiment polarity ("earnings beat",
"guidance cut" aren't obviously positive/negative to a general model), so a
model fine-tuned specifically on financial text was used instead of a
generic one — same reasoning as Phase 2 picking an NLI model trained across
MNLI/FEVER/ANLI rather than a narrower one.

No new dependency was needed — `transformers`/`torch` were already pulled in
for Phase 2's NLI model, and FinBERT loads through the same
`AutoModelForSequenceClassification` API.

## Frontend / API

`finagent/api/main.py` exposes one endpoint, `POST /api/research`, that now
(Phase 5) **streams** the orchestration event trace to the client as Server-
Sent Events as the pipeline runs, instead of blocking on one big JSON
response. `finagent/api/static/index.html` is still a single vanilla
HTML/JS/CSS page (no build step, no framework, by design) — it posts a
question, reads the streamed response incrementally, updates a one-line
status as events arrive, and renders the plan/claims/verdicts once the
stream ends. It's a reasonable stand-in for the UI, but a real reasoning-
trace view (showing the Planner/Analyst/Critic timeline live, not just a
status line) is still Phase 7's job.

**Bridging sync orchestration with an async server.** `run_research()` and
the agents beneath it make blocking calls (Gemini, RSS), so making the
*whole* pipeline async would mean rewriting every agent and the orchestration
loop. Instead, each request's pipeline run happens on a background thread
that pushes `Event`s onto a `queue.Queue`; the response body is a plain
*synchronous* generator that blocks on `queue.get()`, which Starlette detects
and iterates in a thread pool automatically. The server's event loop is never
blocked, and `orchestration/loop.py` didn't need to change at all - it still
just takes a plain callback `event_sink`, which is now `queue.put` instead of
`print`.

**POST + manually-read stream, not GET + the browser's EventSource API.**
`EventSource` only supports GET requests with no body, which doesn't fit a
free-text research question. Instead the frontend calls `fetch()` and reads
`response.body` as a `ReadableStream`, buffering incoming text and splitting
on blank lines to recover each `data: <json>` message — the same
`text/event-stream` wire format, just parsed by hand instead of by a browser
API built around GET.

**A `research_error` event exists only at this layer.** `run_research()`
itself never catches exceptions - a CLI caller just lets them propagate and
crash normally, which is correct for a script. But an unhandled exception on
the background thread would otherwise vanish silently (nothing reads a
thread's return value), so `main.py` wraps the pipeline call, catches any
exception, and emits a `research_error` event with the message before closing
the stream, letting the frontend show it instead of hanging.

Run it:

```bash
uvicorn finagent.api.main:app --reload
```

Then open `http://localhost:8000`.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows Git Bash
pip install -r requirements.txt
cp .env.example .env  # then fill in GEMINI_API_KEY
```

Get a key at https://aistudio.google.com/apikey.

### A note on free-tier quotas

Free-tier Gemini keys have both a per-minute rate limit and a **separate,
much stricter per-day quota, tracked per model**. `gemini-3.5-flash`'s free
tier is 20 requests/day, which a single 4-sub-task research run (~9 calls)
burns through in two or three tries. `BaseAgent._generate_with_retry` retries
on 429s using the server's suggested `retryDelay`, which smooths over the
per-minute limit, but there's no working around an exhausted daily quota —
retries just fail again until the next day. The pipeline therefore uses a
Flash-Lite model (`gemini-3.5-flash-lite`, set in `config.GEMINI_MODEL`),
which has its own daily-quota bucket. If you hit `429 RESOURCE_EXHAUSTED` mentioning
`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, that's this limit, not a
bug — either wait for the daily reset or change `config.GEMINI_MODEL` to a
model with its own quota (then re-record the evals; CI will insist).

## Running it

```bash
python scripts/run_research.py "Why are AI data center buildouts accelerating, and what could constrain them?"
```

With no argument it runs a default sample question. Output is the full event
trace (one JSON block per event, to stdout) followed by a `FINAL RESULT`
section with each sub-task's summary and cited claims.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

This runs the unit tests (groundedness verifier, FinBERT, graders) and the
Phase 6 eval gates. No Gemini calls are made. The first run downloads the
NLI and FinBERT models from HuggingFace (~370MB for NLI) and caches them.
`tests/test_groundedness.py` and `tests/test_sentiment.py` still run on
their own with `python tests/<file>.py` if you want the printed per-case
output.

### Phase 6: eval harness + CI

```bash
python scripts/run_evals.py -v      # full report, lists every individual miss
python scripts/record_evals.py      # re-record Critic/Planner (needs GEMINI_API_KEY)
```

**Grading is rule-based, not LLM-as-judge.** Every score traces back to a
rule in `finagent/evals/graders.py`, and the same inputs always give the
same number. An LLM grader could also score fuzzier qualities, but its own
judgment would then need evaluating, and that's harder to defend than a
confusion matrix.

**Cases are frozen fixtures, and CI never touches the network or Gemini.**
`evals/fixtures/corpus.json` is a real RSS snapshot taken by
`scripts/snapshot_corpus.py`, sentiment scores included. The claim and plan
cases point to snippets in it by id, so each claim case loads as a real
`AnalystOutput` built from real `DataSnippet`s.

**The Critic and Planner use record/replay.** Both are Gemini calls, and CI
has no key. So `scripts/record_evals.py` runs them for real on a dev machine
and commits their outputs to `evals/recordings/`, and CI re-grades those
recordings with the same graders. Each recording stores a fingerprint of the
agent's system prompt and output schema. If either changes,
`tests/test_evals.py` fails with "re-record", so CI can't keep passing on
outputs from a prompt that no longer exists. The model works the same way:
each recording stores the model name, and replay fails with "re-record" if
that no longer matches `config.GEMINI_MODEL`. The Critic recording also stores a
fingerprint of the groundedness verifier (`groundedness.py` + `nli.py`),
because the verifier's flags are part of the Critic's input. Change the
verifier's logic and CI says "re-record the Critic". The fingerprint hashes
the code's syntax tree with docstrings stripped, so editing comments or docs
doesn't force a re-record, but changing a premise, a threshold or the NLI
model name does. That would have caught the stale Critic recording after the
title + body fix, which was only spotted by hand.

**Pinned so nothing outside the repo can shift the numbers.** The verifier
fingerprint only sees repo code. A library upgrade or a new model upload on
the Hub could change verifier outputs with no code diff at all, so
`requirements.txt` pins the local-model stack exactly (torch 2.13.0 CPU,
transformers 5.15.0, tokenizers, huggingface_hub, safetensors, numpy). Both
models are pinned to a Hub commit via `revision=`: DeBERTa NLI at
`6f5cf0a2`, FinBERT at `0bc2ac10`. One honest caveat: CI tests the
graders and catches regressions in the recordings. It does not re-measure
the live model on every push. That only happens when someone re-records.

**What gets measured:**

- **Verifier accuracy.** NLI runs live over 28 hand-labeled claims spread
  across 5 cases. A "positive" is an unsupported claim. Claims are tagged
  by kind (near-verbatim, paraphrase, heavy paraphrase, title-only,
  contradiction, overreach, fabricated number, wrong citation, uncited) for
  a per-kind breakdown.
- **Critic quality.** Four numbers: verdict accuracy (`revise` exactly when
  a case contains an unsupported claim), catch rate (unsupported claims the
  Critic raised an issue on), false-alarm rate (supported claims it raised
  anyway), and override rate (verifier false flags it correctly let
  through). Issues are matched to claims by containment or a fuzzy match,
  because the Critic doesn't always quote a claim exactly. A unit test
  checks that the threshold never matches one fixture claim to another.
- **Plan quality.** Topic coverage (every expected topic shows up in some
  sub-task), structure (2–5 tasks, unique ids), and answerability (the
  production `rss_source.rank()` returns, from the frozen corpus, at least
  one snippet that shares a real content word with the sub-task).

**Regression gates, not targets.** The floors in `tests/test_evals.py` sit
just under the measured baseline. Raise them when the baseline improves.

**Findings from the first run (2026-11-30):**

- *Verifier ignored snippet titles. Fixed.* Both false positives in the
  first run were claims supported only by the snippet's **title**.
  `groundedness.verify()` used `snippet.text` as the NLI premise and never
  saw the headline, even though the Analyst is shown both and may cite
  either. The premise is now `"{title}. {text}"`, or just the title for
  headline-only items, which some Investing.com entries are. The
  heavy-paraphrase case passed both before and after, so the paraphrase
  problem noted in Phase 3 didn't show up on this set.

  | Verifier, 28 labeled claims | Before (body only) | After (title + body) |
  |---|---|---|
  | Precision | 83% (10/12) | **100%** (10/10) |
  | Recall | 100% (10/10) | 100% (10/10) |
  | Accuracy | 93% (26/28) | **100%** (28/28) |
  | Title-only claims passed | 0/2 | 2/2 |

  | Critic (gemini-3.5-flash-lite) | Before | After (re-recorded) |
  |---|---|---|
  | Verdict accuracy | 5/5 | 5/5 |
  | Catch rate | 10/10 | 10/10 |
  | False-alarm rate | 0/18 | 0/18 |
  | Verifier false flags it overrode | 2/2 | n/a (no false flags left) |

  The Critic was already overriding the two spurious flags itself, so the
  pipeline's final verdicts didn't change. The fix makes the verifier a
  trustworthy signal on its own instead of one the Critic has to second-
  guess. The Critic was re-recorded after the fix because its recording
  stores the verifier flags it was shown. 100% on 28 claims is a small set
  passing, not proof the verifier is solved; the paraphrase weakness is
  still real and needs harder cases to measure.
- *Ranking: `rss_source.rank()` counts stopwords and substrings.* "the"
  counts as a match, and "ai" matches "said", so almost any query "finds"
  snippets. Calling `rank()` alone would make answerability look perfect,
  which is why the eval also requires a shared content word.
- *Two of the four feeds were dead, and nothing said so. Fixed.* At
  snapshot time MarketWatch returned HTTP 400 and Yahoo Finance HTTP 404.
  `rss_source` failed open as designed, but only through a `logger.warning`
  that nothing displayed, so live runs had silently been using half their
  sources. Now every feed failure prints a `WARNING: news feed '...' failed`
  line to stderr. The run still continues, because one dead feed shouldn't
  kill a research question, but it can no longer pass for a healthy run.
  Replacements: MarketWatch's official feed hosted by Dow Jones
  (`feeds.content.dowjones.io/public/rss/mw_topstories`), and Yahoo's
  headline feed scoped to `^GSPC`. Yahoo has retired all of its general
  news RSS URLs, and the S&P 500 feed returns market-wide news. All four
  feeds were confirmed live on 2026-11-30 (59 snippets, up from 30). The
  frozen eval corpus was deliberately *not* re-snapshotted: it is a fixed
  test set, and changing it would invalidate the labeled cases and the
  recordings.

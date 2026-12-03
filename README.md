# Travel planner

A multi-agent trip planner that turns a free-text request into a day-by-day itinerary with
costs computed in code, places cited to Wikivoyage, and a human approval step. It runs on the
Groq free tier.

Live demo: https://travel-planner-w0uw.onrender.com. The home page links recorded example trips
that replay without any model calls, so the demo works even when the free model quota is used
up. On Render's free plan the first visit after 15 idle minutes takes about a minute to wake up.

## Problem

A trip plan is only useful if it is complete, adds up, cites real places, stays on task and is
cheap enough to run on a free model tier (8,000 tokens per minute, 200,000 per day). The
project's first version, a single ReAct agent, was measured against that on five requests:
none of the four itinerary requests produced a complete plan, and its stated budget did not
match its own table. Details in [evals/baseline/SUMMARY.md](evals/baseline/SUMMARY.md).

## Approach

- **Guard first.** A fine-tuned MiniLM classifier (ONNX, int8, 20 ms on CPU) refuses off-topic
  requests and prompt injections before any LLM call.
- **Typed request and plan.** The LLM fills Pydantic models through strict JSON-schema output;
  dates, day counts, currencies and constraints are validated in code.
- **Agents with narrow tools.** A deterministic supervisor routes to a researcher
  (Wikivoyage guide search), a logistics agent (weather, transport) and a planner that writes
  at most three days per call and may only cite evidence it was given.
- **Model routing within a free tier.** Groq's free limits are per model, so only the planner
  uses `gpt-oss-120b`; parsing, research, logistics and the critic use `gpt-oss-20b`. Each role
  falls back to the other model on a rate limit, a model that hits its daily limit is skipped
  for 15 minutes, and when both are out the page says so and points to the recorded examples.
  A two-day plan measured 7 seconds and 3,873 / 1,594 tokens, down from 10,000 to 25,000 tokens
  when every call used the large model.
- **Arithmetic in code.** Costs are converted with ECB rates and `Decimal`, rounded per line,
  and summed into day, category and trip totals.
- **Critic and repair.** Deterministic checks (day count, budget within 5%, lodging,
  grounding, dietary and no-flight rules, times, leaked tool syntax) run before an LLM review;
  at most two repair rounds.
- **Human approval.** Plans pause at a LangGraph interrupt; the traveller approves or asks for
  a change. Threads are checkpointed in SQLite.
- **Measured.** A guard comparison, a retrieval evaluation, a 30-case golden set with recorded
  cassettes that CI replays on every push, and OpenTelemetry spans with token counts and cost.

## Results

### Against the original agent

Same requests, Groq `openai/gpt-oss-120b`, free tier. The baseline was recorded on 2026-12-02;
"now" is the recorded eval run of the multi-agent graph from the same day.

| Request | Baseline | Now | Tokens in/out, baseline | Tokens in/out, now |
|---|---|---|---|---|
| Lisbon, 3 days, 1200 EUR | cut off on day 2 | complete, all checks pass | 8,144 / 3,570 | 6,760 / 3,864 |
| Kyoto, 5 days, vegetarian | HTTP 429 twice, no output | complete, all checks pass | - | 16,775 / 8,781 |
| Montreal, wheelchair, no flights | cut off on day 2 | complete, all checks pass | 18,088 / 4,291 | 3,247 / 1,792 |
| Reykjavik, family of four | cut off before the itinerary | complete, all checks pass | 34,943 / 7,358 | 11,543 / 5,313 |
| Paris, 100 USD with flights | declined | declined with a realistic minimum | 622 / 804 | about 3,000 / 600 |

On those four plans the LLM judge (gpt-oss-20b, written rubric, 1 to 5) averaged feasibility
3.5, relevance 4.25 and clarity 3.5. After the researcher moved to Wikivoyage retrieval, Lisbon
was recorded again: 6 LLM calls, 6,284 / 2,954 tokens, 9 seconds, every check passing and a
judge score of 4 / 4 / 4. All nine guard and off-topic cases in the golden set were classified
correctly. The full 30-case set is recorded with `make eval`; see Limitations.

### Guard classifier

180-row stratified sample of the test split (60 per class); full results in
[evals/guard/REPORT.md](evals/guard/REPORT.md).

| Model | Macro F1 | Injection recall | p50 latency | USD per 1k requests |
|---|---|---|---|---|
| Keyword list (original) | 0.23 | 0.10 | under 0.1 ms | 0 |
| TF-IDF and logistic regression | 0.94 | 0.88 | 2 ms | 0 |
| gpt-oss-20b as a judge | 0.92 | 0.85 | 376 ms | 0.063 |
| Llama Prompt Guard 2 86M (binary) | 0.50 | 0.80 | 235 ms | 0.004 |
| **MiniLM fine-tuned, ONNX int8** | **0.98** | **0.95** | **20 ms** | 0 |

On the full test split (1,429 rows) the shipped model scores macro F1 0.98 and on a
hand-written adversarial set 0.92. The operating threshold blocks 0.42% of test travel
requests. Confusion matrix and misclassified examples are in the report.

### Retrieval

60 labelled queries over 16,330 Wikivoyage chunks from 213 pages, whole corpus.

| Method | Recall@5 | Recall@10 | nDCG@10 | p50 latency |
|---|---|---|---|---|
| BM25 | 0.750 | 0.800 | 0.665 | 1 ms |
| Dense, bge-small | 0.967 | 1.000 | 0.915 | 9 ms |
| Hybrid, reciprocal rank fusion | 0.883 | 0.967 | 0.845 | 11 ms |
| Hybrid and cross-encoder rerank | 0.983 | 0.983 | 0.903 | 1,226 ms |

The guide tool uses dense retrieval restricted to the destination's page. Caveats are in
[evals/rag/REPORT.md](evals/rag/REPORT.md).

## What went wrong

Problems found while building, each found by running the system rather than by reading code.
The dated log is [docs/build-log.md](docs/build-log.md).

- **The original model disappeared.** `llama-3.3-70b-versatile` returned 404 for the project
  key, so the baseline itself runs on gpt-oss-120b.
- **Tool bugs in the original code.** Weather was requested without metric units (Kelvin shown
  as Celsius), the "forecast" covered 30 hours, and place search returned `None` when Google
  had no result. Found by calling the tools directly while building the baseline.
- **Groq rejected valid times.** Pydantic's `time` type becomes `format: time`, which Groq's
  server-side validator reads as `HH:MM:SS`, so every `"14:00"` failed with HTTP 400. Found on
  the first live run after the fake-LLM tests passed.
- **Function calling broke on long outputs.** Long planner responses came back as invalid
  JSON. Strict JSON-schema mode fixed it; checked against the live API before switching.
- **Shallow research.** The model often made one search, so every item cited the same
  attractions result and nothing included accommodation. Required searches are now added in
  code and grounding checks that the cited text mentions the place.
- **Five-day plans came back with three or four days,** even after repair. Raising reasoning
  effort truncated the output instead. Planning in three-day chunks fixed it.
- **A length shortcut in the guard data.** Public jailbreak prompts average 1,457 characters
  against 58 for travel requests. Travel-wrapped injections were added and recall is reported
  by length; short injections remain the weakest bucket.
- **int8 quantisation cost recall** until per-channel quantisation was used.
- **The CI eval gate would have failed on import** of scikit-learn, which is not installed in
  CI. Found when the optional ML packages were removed from the local environment.
- **Stale cassettes would have replayed silently** because the tool wrapper caught the "no
  recording" error. Missing recordings now fail.
- **The free daily token limit** stopped the first golden-set recording after four plans.

## Architecture

[docs/architecture.md](docs/architecture.md) has the component and sequence diagrams, state
and checkpoint design, decision records and failure modes. [docs/mcp.md](docs/mcp.md) covers
the MCP server and Claude Desktop setup.

```
src/travel_planner/
  api/            FastAPI routes, request policy (guard, limits, slots), plan service
  web/            server-rendered pages, CSS, fonts, one progress script
  agents/         graph, nodes, state, checks, prompts, tool bindings, checkpointer
  domain/         TripRequest, Itinerary, Money, pricing
  tools/          weather, currency, web search
  rag/            Wikivoyage ingest, chunking, index, retrieval, evaluation
  guard/          dataset, training, ONNX export, classifier, evaluation
  mcp_servers/    FastMCP server
  observability/  OpenTelemetry tracing, usage log
  evals/          golden-set runner, cassettes, checks, judge
```

## How to run

Requirements: [uv](https://docs.astral.sh/uv/) and keys for Groq (free), OpenWeatherMap (free)
and Tavily (free tier).

```bash
uv sync
cp .env.example .env        # fill in GROQ_API_KEY, OPENWEATHERMAP_API_KEY, TAVILY_API_KEY
uv run uvicorn travel_planner.api.app:app --reload
```

Open http://localhost:8000. The JSON API is documented at `/docs`.

```bash
make test          # pytest
make lint          # ruff check and format check
make eval-replay   # golden set from recorded cassettes, no API key
make eval          # record missing cassettes live (uses the daily token budget)
docker compose up --build
```

The guard and the retrieval index are committed. To rebuild them: `uv sync --group ml`, then
`make guard-data guard-train guard-export guard-eval`, and
`uv run python -m travel_planner.rag.ingest`, `rag.index`, `rag.evaluate`.

Deployment: `render.yaml` defines one Docker web service on Render's free plan. Set
`GROQ_API_KEY`, `OPENWEATHERMAP_API_KEY` and `TAVILY_API_KEY` in the dashboard; the API keys are
generated.

## Limitations

- The CI gate replays 11 recorded cases (a full plan, a clarification and nine guard and
  injection cases). The other 19 golden cases are defined but not recorded: recording them
  costs most of a day's free token budget, so they were left out on purpose. `make eval`
  records them when wanted.
- Many sights come back without a price, so totals understate real spend; the plan says how
  many items are unpriced.
- Opening hours are only checked by the LLM critic, not against data.
- The guard is English-only and misses about one in six short injections.
- The retrieval queries were generated by an LLM and reviewed once, not labelled by people.
- On Render's free plan the disk is not persistent, so checkpoints do not survive a restart.
- Render's free plan has 512 MB of memory. With dense retrieval the app peaks at about 590 MB,
  so the Render blueprint sets `RETRIEVAL_METHOD=bm25` (peak about 450 MB). BM25 scored
  recall@5 0.75 against 0.97 for dense on the whole corpus; searches are restricted to the
  destination's page, which narrows the gap. On a host with more memory, leave the default.
- The free tier still caps the live demo: with routing a plan uses about 2,500 large-model
  tokens, which allows on the order of 50 to 80 plans a day across both models. The deployed
  daily cap is 40 requests to keep a margin.

Guide content: Wikivoyage, CC BY-SA 4.0. Intent data: CLINC150, CC BY 3.0. Injection data:
deepset/prompt-injections and jackhhao/jailbreak-classification, Apache-2.0. Fonts: Fraunces
and IBM Plex Mono, SIL Open Font License.

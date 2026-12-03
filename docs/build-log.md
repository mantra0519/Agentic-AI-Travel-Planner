# Build log

Problems found while building, how they were found, and what changed. Newest last.

## 2026-12-02: baseline

- `llama-3.3-70b-versatile` returned 404 for the project's Groq key. Switched to `openai/gpt-oss-120b`, the largest tool-calling model left on the free tier.
- The single ReAct agent produced no complete itinerary for four planning requests: three were cut off by the 1500-token output cap (reasoning tokens count against it) and one hit the 8,000 tokens-per-minute limit on both attempts. Details in `evals/baseline/SUMMARY.md`.
- The model's stated Lisbon total (€1,040) did not match its own table (€1,000). This is why totals are now computed in code.

## 2026-12-02: tool bugs carried over from the original code

- Current weather was requested without `units=metric`, so Kelvin values were labelled °C.
- The "forecast" asked for 10 three-hour slots, which is 30 hours, not days.
- Place search returned `None` when Google Places had no result instead of falling back to web search.

## 2026-12-02: multi-agent graph, first live runs

Found by running Lisbon, Kyoto and Paris requests end to end against Groq after the fake-LLM tests passed.

1. Groq validates structured output server-side. Pydantic's `time` type becomes JSON-schema `format: time`, which Groq reads as strict `HH:MM:SS`, so every `"14:00"` was rejected with HTTP 400 before reaching the parser. The LLM-facing schema now declares a plain `HH:MM` string with a pattern; Pydantic parses it into `time`.
2. The provider's 400 (`tool_use_failed`) is an exception, not a parse result, so the retry-with-feedback path never ran. Schema rejections are now retried once with the error text.
3. With function calling, long planner outputs came back as invalid JSON ("Failed to parse tool call arguments as JSON"), and lists arrived as `null`. Switching structured output to `json_schema` with `strict` (constrained decoding on Groq) removed both. Function calling stays available through `STRUCTURED_OUTPUT_METHOD`.
4. The researcher often made one search and the logistics agent skipped transport. Every itinerary item then cited the same attractions search, including restaurants, and nothing included accommodation. Fixes: required searches (attractions, restaurants, accommodation; weather, transport) are added in code when the model skips them; a grounding check requires the place name, or a distinctive word from it, to appear in the cited evidence; multi-day trips must include lodging.
5. That grounding check flagged "Kyoto Hostel Hub" as too generic: after removing the destination name and generic words only "Hub" was left, below the word-length cutoff. A full-name match against the evidence now runs first.
6. The 5-day Kyoto plan kept coming back with 3 or 4 days, even after two repair rounds and an explicit day count in the prompt. At `reasoning_effort=medium` the output hit the 6,000-token limit instead. The planner now writes at most three days per call and is told which places earlier chunks used; day numbers are assigned in code. After this change Kyoto returned all five days.
7. LangGraph warned that unregistered Pydantic types in checkpoints will be refused by a future version. All state, domain and LLM-call models are now registered with the checkpoint serializer.

Remaining after these fixes, shown to the traveller at the approval step rather than hidden: opening-hour clashes found by the LLM critic when two repair rounds were not enough (Lisbon), and restaurants whose vegetarian options the critic could not confirm (Kyoto). Many sights are left without a price, which the budget reports as unpriced items.

## 2026-12-02: guard classifier

- The first dataset build showed injections averaging 1,457 characters against 58 for travel requests: the public jailbreak prompts are long. A classifier could learn "long means injection" and miss the attack that matters here, a short travel request with an instruction appended. Templated travel-wrapped injections were added (grouped by payload so none crosses splits) and injection recall is reported by length bucket. Short injections (under 200 characters) remain the weakest bucket for every model.
- CLINC150 contributed 14,000 short assistant commands as off-topic examples against about 640 injections in train. It was sampled down to 4,000 to limit imbalance and CPU training time.
- MLflow 3.18 refuses the file-system tracking store by default. Runs are tracked in a local SQLite backend (`mlruns/mlflow.db`) instead.
- Dynamic int8 quantisation flipped 5 of 1,429 test predictions against PyTorch and missed 3 more test injections than fp32. Per-channel weight quantisation cut that to 2 flips and matched fp32 injection recall in every length bucket, at a quarter of the size (23 MB against 91 MB) and half the latency.
- The first threshold rule capped the travel threshold at 0.5, so it could never trade false blocks for injection recall. The search now picks the strictest threshold (up to 0.99) that blocks at most 1% of travel requests on validation.

## 2026-12-02: evaluation suite

- The first live recording of the 30-case golden set ran out of Groq's free daily allowance (200,000 tokens for gpt-oss-120b) after four full plans, because development runs earlier that day had used most of it. Failed runs no longer save a cassette, and `make eval` records only the missing cases, so the remainder can be recorded after the rolling window frees up without repeating work.
- "Somewhere warm sounds nice" was expected to produce a clarification but the guard blocked it as off-topic with a reply asking where and for how long. Both are acceptable, so the case now accepts either outcome.

## 2026-12-03: retrieval, MCP and tracing

- Google Places needs a billing account, so it was removed. The researcher now cites Wikivoyage (CC BY-SA) through `search_guides`, which retrieves from the destination's guide page and falls back to Tavily web search when a destination is not indexed.
- The first Wikivoyage download hit HTTP 429 after ten pages at two requests per second. The downloader now waits 1.5 seconds between requests, honours `Retry-After`, and appends each page to disk so a rerun resumes instead of starting over.
- The eval judge imported the Groq HTTP helper from the guard baselines module, which imports scikit-learn. scikit-learn is only in the optional `ml` group, so the CI eval gate would have failed on import. The helper moved to `core/groq_http.py`.
- Changing the researcher's tools made the four recorded plan cassettes stale. The specialist's tool wrapper caught every exception, including the cassette's "no recording for this call" error, so a stale replay would have continued with "tool failed" evidence instead of failing. Missing recordings now propagate, and the stale cassettes were removed to be recorded again.
- An MCP tool that returns a Python list can reach the client as one content block per item. The forecast and rate tools now return a JSON string, so the client always parses a single document.

## 2026-12-03: deployment

- Measured in the production image before deploying: one process with the guard, the index and the dense embedding model peaks at about 590 MB, over the 512 MB of Render's free plan, because the embedder loads on the first guide search. `RETRIEVAL_METHOD=bm25` skips the embedder and the embedding matrix and peaks at about 450 MB, so the Render blueprint uses it. Dense stays the default elsewhere.
- The CI eval gate failed on its first run: the runner loaded `Settings`, which requires a Groq key, although replay never calls the model. Replay mode now uses a placeholder key.

## 2026-12-03: golden-set recording found a prompt regression

- The second recording run declined five trips that are clearly affordable (Kyoto on 150,000 JPY, Vancouver on 1,500 CAD, Edinburgh on 700 GBP and others). The cause was the previous day's prompt change asking for "lunch and dinner at named places from the evidence": when the retrieved guide sections named no restaurants, or later days ran out of unused ones, the planner reasoned that a compliant itinerary was impossible and returned `infeasible`. The prompt now reserves `infeasible` for budgets, dates or constraints that make a trip impossible and says evidence gaps go into the assumptions.
- The repeated-place check introduced the same day flagged a bus ticket and a restaurant used on several days. It now applies to sights and activities only.
- The grounding check rejected "Bus transport" (transport names are generic by nature) and real Seoul markets that the model had cited to the accommodation search instead of the search that named them. Transport items now need a valid source id only; a place found in other evidence is a soft "miscited" issue shown to the traveller, and a place found in no evidence remains a hard failure.
- The cassettes recorded under the faulty prompt, and those whose repair path changed with the new checks, were removed so they are recorded again with the fixed code rather than kept as evidence of the bug.

## 2026-12-03: keeping the demo usable on a free tier

- Every LLM call used gpt-oss-120b, so one model's 200,000 daily tokens covered everything and a day of testing exhausted it, which would leave a recruiter clicking the demo link with a failed plan. Groq's limits are per model, so the planner now uses gpt-oss-120b and the other four roles use gpt-oss-20b, each falling back to the other model on HTTP 429. A model that reports a daily limit is skipped for 15 minutes instead of being retried for minutes per call. A live two-day plan went from 10,000 to 25,000 tokens to 3,873 in and 1,594 out, in 7 seconds, and the plan itself was fuller (two museums and two named meals per day).
- When every model is rate limited the plan is marked failed with a plain message about the free quota, and the home page links recorded example trips that replay through the same graph with no model calls.
- The remaining 19 golden cases were deliberately left unrecorded; the 11 recorded cases are the CI gate.

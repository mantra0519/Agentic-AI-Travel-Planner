# Baseline: single ReAct agent, before the rebuild

Recorded 2026-12-02 against commit `6129ff6` (recorded as `6c54ae4` in `results.json`, before the history was rewritten). The code is unchanged from `e07b8db` except for the Groq model name. `llama-3.3-70b-versatile` returns 404 for this key, so the baseline uses `openai/gpt-oss-120b`. Groq free tier, `LLM_MAX_TOKENS=1500`. Raw data is in `results.json`. Each plan is the agent's final message, saved as `<request_id>.md`.

The script that produced it, `evals/baseline/run_baseline.py`, lives in commit `9f945c5`; the single-agent code it drives was removed when the multi-agent graph replaced it. To re-run: `git worktree add ../baseline 9f945c5`, then `uv run python evals/baseline/run_baseline.py` inside that worktree (`--only <request_id> ...` appends new attempts).

## Results

| Request | Attempt | Status | Latency (s) | LLM calls | Tokens in / out | Est. cost (USD) | Tool calls (distinct) | Output complete |
|---|---|---|---|---|---|---|---|---|
| lisbon_3d_eur | 1 | success | 23.4 | 7 | 8,144 / 3,570 | 0.0052 | 6 (6) | no, cut off on day 2 |
| kyoto_5d_vegetarian_jpy | 1 | 429 TPM | 39.5 | - | - | - | - | no output |
| kyoto_5d_vegetarian_jpy | 2 | 429 TPM | 126.3 | - | - | - | - | no output |
| montreal_2d_wheelchair_noflight | 1 | success | 85.7 | 14 | 18,088 / 4,291 | 0.0090 | 13 (6) | no, cut off on day 2 |
| reykjavik_4d_family_usd | 1 | success | 202.3 | 23 | 34,943 / 7,358 | 0.0168 | 22 (9) | no, cut off before the itinerary |
| paris_7d_impossible_budget | 1 | success | 2.2 | 1 | 622 / 804 | 0.0008 | 0 (0) | yes, declines the budget |

The cost is an estimate at Groq's list price for gpt-oss-120b: $0.33 per million input tokens and $0.71 per million output tokens. Runs on the free tier are billed $0. Failed runs record no tokens because the exception discards the message history, so their real usage is undercounted.

## Observations

1. **No complete itinerary.** Of the four itinerary requests, one failed on both attempts and three were cut off before the plan finished. The output cap is 1500 tokens and includes gpt-oss's reasoning tokens. The prompt asks for two full plans plus hotels, restaurants, transport, weather and a cost breakdown, which does not fit.
2. **Free-tier rate limit.** Kyoto failed twice with HTTP 429 on Groq's 8,000 tokens-per-minute limit. A single request goes over the limit by itself, because every loop iteration resends the growing tool history.
3. **Arithmetic the LLM does itself.** In the Lisbon cost table the categories add up to €1,000 (300 + 240 + 140 + 180 + 140), but the model states a total of €1,040. It also cites a tool total of €760.4 that matches neither figure. The calculator tools were called, but nothing ties the stated numbers to their results.
4. **Redundant tool calls.** Reykjavik made 22 calls to 9 distinct tools. It called `search_attractions` and `search_restaurants` four times each. Montreal called `search_transportation` four times. The TTL cache makes repeated calls with the same arguments free, but each result is still added to the context and resent to the model.
5. **Latency grows with the loop.** Latency runs from 23 s with 6 tool calls to 202 s with 22. The API's default `AGENT_TIMEOUT_SECONDS=150` would have returned a 504 for Reykjavik.
6. **Nothing is machine-checkable.** The output is free-form Markdown with emoji headings. Day count, totals, currency and constraint handling can only be checked by reading it. For example, it is not checkable whether the Montreal plan respects "no flights" and wheelchair access across the whole trip.
7. **One thing works.** The impossible Paris request was declined with a cost breakdown and alternatives, without calling any tools.

These are the numbers the rebuilt system is compared against in the main README.

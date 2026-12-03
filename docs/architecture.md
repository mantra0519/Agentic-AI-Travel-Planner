# Architecture

## Problem

"Plan me a trip" is an unclear request. A useful answer has to be complete (every day planned,
somewhere to sleep), correct where correctness is checkable (the day count, the arithmetic, the
currency), grounded (places that exist, with a source), safe (the assistant cannot be talked
out of its role), and affordable to run on a free model tier with an 8,000 tokens-per-minute
limit. The original single ReAct agent failed most of these: none of four itinerary requests
produced a complete plan, and its stated budget total did not match its own table
(`evals/baseline/SUMMARY.md`).

The design below splits the work so that each of those properties has an owner that can be
tested on its own: a classifier for safety, retrieval for grounding, code for arithmetic,
deterministic checks for correctness, a person for the final decision.

## Components

```mermaid
flowchart LR
    U[Browser] -->|HTML forms, SSE| W[FastAPI web pages]
    C[API client] -->|X-API-Key, JSON or SSE| A[FastAPI /plans]
    W --> P[Policy: guard, rate limit, daily cap, concurrency slot]
    A --> P
    P -->|ONNX int8| G[Guard classifier]
    P --> S[PlanService]
    S --> L[LangGraph graph]
    L <--> K[(SQLite checkpointer)]
    L --> T{Tool transport}
    T -->|local| X[Tools in process]
    T -->|mcp| M[FastMCP server over stdio]
    X --> R[Wikivoyage retriever: bge-small, BM25]
    X --> E[Tavily, OpenWeatherMap, Frankfurter]
    M --> R
    M --> E
    L --> Q[Groq gpt-oss-120b through ChatClient]
    S --> O[OpenTelemetry spans]
    P --> D[(SQLite usage log, /admin/stats)]
```

Everything runs in one Python service. The web pages are server-rendered Jinja templates with
one small script that reads server-sent events; the JSON API serves the same plans.

## Request sequence

```mermaid
sequenceDiagram
    participant B as Browser
    participant W as Web route
    participant G as Guard
    participant S as Graph
    participant LLM as Groq
    participant H as Traveller

    B->>W: POST /trips (question)
    W->>G: classify(question)
    alt off_topic or prompt_injection
        G-->>W: blocked
        W-->>B: form with a message (no LLM call)
    else travel_request
        W-->>B: 303 to /trips/{id}
        B->>W: GET /trips/{id}/events (SSE)
        W->>S: stream(initial state)
        S->>LLM: parse into TripRequest
        S->>LLM: researcher tool calls (search_guides)
        S->>LLM: logistics tool calls (weather, transport)
        S->>LLM: planner, at most 3 days per call
        S->>S: budget: rates and totals in code
        S->>S: critic: deterministic checks
        S->>LLM: critic: soft review
        opt hard or blocking issues, at most 2 rounds
            S->>LLM: planner repairs with the issue list
        end
        S-->>W: interrupt (awaiting approval)
        W-->>B: progress events, then reload
        H->>W: approve, or edit with instructions
        W->>S: resume (Command)
        S-->>B: approved plan, or a new draft for review
    end
```

## Graph and state

Nodes: `parse`, `supervisor`, `researcher`, `logistics`, `planner`, `budget`, `critic`,
`await_approval`, `human_review`. The supervisor is a pure function of state: research, then
logistics, then planning. The critic decides between a repair round and the approval step;
the approval step uses LangGraph's `interrupt` and resumes with `Command(resume=...)`.

`PlanState` holds the request, the evidence list (every tool result, numbered `S1`, `S2`,
...), the draft, the priced itinerary, issues, repair and edit counters, and a list of steps
with every LLM call's tokens and latency. The planner may only cite evidence ids; the sources
shown to the traveller are attached in code from those ids.

Checkpoints are written after every node. The thread id is the plan id, so a plan survives a
restart and can be resumed or inspected later (`GET /plans/{id}`). SQLite is the default,
`memory` is used in tests, and a `postgres://` URL switches to the Postgres saver when that
package is installed. All Pydantic types stored in checkpoints are registered with the
serializer, because LangGraph is moving to refuse unregistered types.

## Decision records

**LangGraph over a hand-written loop.** The requirements were checkpoints, resumable human
approval and a bounded repair loop. LangGraph provides checkpointing and `interrupt`
directly; the graph stays declarative and each node is a plain function that tests can run
with a fake LLM. The cost is a framework dependency and some ceremony for state reducers.

**A deterministic supervisor.** The routing is fixed (research, logistics, plan), so an LLM
router would add tokens, latency and nondeterminism without a decision to make. The
specialists still use the LLM to choose their tool calls, and code adds any required search
the model skipped.

**Totals in code.** The baseline's LLM stated €1,040 for a table that summed to €1,000. The LLM
now estimates individual costs in any currency; conversion uses ECB rates from Frankfurter and
`Decimal`, each line is rounded to cents, and totals are sums of those lines so the displayed
table always adds up.

**A fine-tuned guard over an LLM judge.** On the same sample the fine-tuned MiniLM scored macro
F1 0.978 at 20 ms on one CPU thread and no per-request cost; a gpt-oss-20b judge scored 0.922 at
376 ms and about 6 cents per thousand requests; Llama Prompt Guard 2 cannot express off-topic.
The guard runs before any LLM call, so it is also the cheapest place to refuse a request. Its
weakness is short injections (about 83% caught under 200 characters), which is why the graph
does not rely on it alone: tools cannot reveal the prompt or secrets, and outputs are checked
for leaked tool syntax.

**Dense retrieval, filtered to the destination.** Measured on 60 labelled queries, dense
retrieval (recall@5 0.967) beat the BM25 and dense hybrid (0.883) and the reranker added 1.6
points for 1.2 seconds per query. The queries were LLM-generated paraphrases, which favours
dense retrieval, so BM25 stays in the code and the evaluation; the guide tool uses dense
retrieval restricted to the destination's page.

**MCP as a transport, not a rewrite.** The tools are published as one FastMCP server so that
other clients (Claude Desktop, another agent) can use them. The graph depends on small
interfaces (guides, web search, forecast, rates) and `TOOLS_TRANSPORT=mcp` swaps in an
implementation backed by the MCP server; prompts, tool schemas and cassettes are unchanged.

**Strict JSON-schema structured output.** Function calling broke on long planner outputs on
Groq (invalid JSON, nulls in list fields). Strict `json_schema` mode constrains generation and
removed both failures; function calling remains a setting.

**Server-rendered pages.** One service to deploy, no build step, and the API key never reaches
a browser.

## Failure modes

| Failure | What happens |
|---|---|
| LLM timeout or provider error | The Groq client retries (6 attempts). If the graph still raises, the plan is marked `failed` in the checkpoint, the API returns 502 with the plan id, the web page shows the message. |
| Schema rejection by the provider | Retried once with the provider's error text as feedback. |
| Free-tier rate limit (8K tokens per minute, 200K per day) | Per-minute limits are retried with backoff. The daily cap (`DAILY_REQUEST_CAP`) refuses new plans before the provider does; the concurrency slot (`MAX_CONCURRENT_AGENT_RUNS`) stops parallel requests sharing one minute's budget. |
| Tool outage | The tool returns "tool failed" as evidence instead of raising; the planner works with what it has and the critic flags ungrounded items. |
| Destination not in the Wikivoyage index | Guide search returns nothing and the tool falls back to Tavily web search. |
| Currency not covered by the ECB | Pricing raises a missing-rate issue that the planner is asked to fix; if it cannot, the plan reaches review with the issue open (`buenos_aires_3d_ars` in the golden set). |
| Critic never satisfied | At most two repair rounds; remaining issues are shown to the traveller at the approval step instead of looping. |
| Planner returns too few days | The day-count check sends it back; planning in three-day chunks keeps outputs short enough that this became rare. |
| Injection that slips past the guard | The model has no tool that reveals prompts or secrets, outputs go through the leaked-syntax check, and a person approves every plan. The guard's misses are listed in `evals/guard/REPORT.md`. |
| Restart during a plan | The checkpoint holds the state after the last node; `GET /plans/{id}` shows it. On Render's free tier the disk is not persistent, so checkpoints only survive restarts with a persistent disk or Postgres. |

## Observability

Every request, graph node, LLM call and tool call produces an OpenTelemetry span. LLM spans
carry `gen_ai.operation.name`, `gen_ai.system`, `gen_ai.request.model`,
`gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens`, plus an estimated cost at list
price; tool spans carry `gen_ai.tool.name`. Spans go to the console by default and to an OTLP
collector when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. `/admin/stats` aggregates the SQLite usage
log: success rate, p50 and p95 latency, tokens and cost per day, and guard blocks by class.

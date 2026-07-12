# 🌍 AI Travel Planner

An agentic travel-planning application built with [LangGraph](https://langchain-ai.github.io/langgraph/). Ask it to plan a trip and it uses live tools — weather, place search, currency conversion, and cost math — to produce a full itinerary with hotels, attractions, restaurants, transportation, and a day-by-day budget breakdown.

### 🔗 [Live demo](https://travel-planner-frontend-ungx.onrender.com/)

> Hosted on Render's free tier. If it's been idle for a while, the first request can take up to a minute while the backend wakes up — the app will tell you and offer a Retry button if that happens.

## Tech stack

**Backend & agent**
- **FastAPI** — the API layer: auth, rate limiting, input validation, structured error handling
- **LangGraph** — the ReAct-style agent loop that chains tool calls together
- **LangChain** — LLM and tool integration framework
- **Groq** (default) / **OpenAI** — LLM providers, swappable via config

**Frontend**
- **Streamlit** — chat-based UI

**Resilience & security**
- **slowapi** — per-IP rate limiting, plus a global concurrency cap and an optional daily request cap
- **tenacity** — retry with exponential backoff on external API calls
- **cachetools** — TTL response caching on tool calls
- **Pydantic / pydantic-settings** — request validation and fail-fast startup config checks
- API key authentication, sanitized error responses, and a prompt-injection heuristic guard

**Data & integrations**
- **Google Places API** / **Tavily** — place search, with automatic fallback between them
- **OpenWeatherMap** — live weather
- **Frankfurter API** — currency conversion
- **SQLite** — usage tracking (`/admin/stats`)

**Infra**
- **Docker** / **Docker Compose** — containerized local and production parity
- **Render** — production hosting
- **pytest** / **ruff** — testing and linting

## Features

- Complete day-by-day itinerary with two variants: mainstream tourist spots and off-the-beaten-path options
- Live weather, hotel/restaurant/attraction suggestions, transportation options, and a full cost breakdown
- Chat-style UI with conversation history and one-click plan download
- Production-grade backend: authenticated endpoints, rate limiting, request timeouts, structured logging with per-request tracing, and usage analytics

## Setup

**Requirements:** Python 3.10+

```bash
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash; use venv\Scripts\activate.bat on cmd
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env`. At minimum, set `MODEL_PROVIDER` (`openai` or `groq`) and the matching API key — the app refuses to start without it. See `.env.example` for the full list of variables and what each one does.

### Run locally

In two terminals:

```bash
uvicorn main:app --reload --port 8000
```

```bash
streamlit run streamlit_app.py
```

Then open the Streamlit URL it prints (default `http://localhost:8501`).

### Run with Docker

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) with virtualization enabled (Intel VT-x / AMD-V in your BIOS/UEFI, plus WSL2 on Windows). If Docker Desktop refuses to start with a "virtualization not detected" error, that setting is off at the firmware level and needs to be enabled there first — a one-time fix, not a Docker issue.

```bash
docker compose up --build
```

This starts the backend on `:8000` and the Streamlit UI on `:8501`, wired together automatically. Generated plans, logs, and the usage database persist to `./output`, `./logs`, `./data` on the host.

## Architecture

```
streamlit_app.py  --(HTTP + X-API-Key)-->  main.py (FastAPI)
                                              |
                                              v
                                    agent/agentic_workflow.py
                                      (LangGraph agent loop)
                                              |
                          -----------------------------------------
                          |            |              |           |
                       weather    place search   currency conv  expense calc
                       (OpenWeatherMap)  (Google Places / Tavily)  (Frankfurter)
```

Every request: validates input → checks the prompt-injection heuristic → runs the agent (with a timeout and one automatic retry) → saves the plan to `output/*.md` → logs the outcome to SQLite → returns the answer.

## API reference

All endpoints except `/health` require the `X-API-Key` header (skipped only if `BACKEND_API_KEY` is left unset — local-dev convenience, not for production).

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/health` | GET | none | Liveness check |
| `/query` | POST | `X-API-Key` | Body: `{"question": "..."}` (3-500 chars). Returns `{"answer", "saved_as", "request_id"}` |
| `/admin/stats` | GET | `X-API-Key` (admin) | Aggregate usage stats: request counts, success rate, avg latency, recent errors |

## Deployment

Deployed on [Render](https://render.com) as two separate Web Services built from the included `Dockerfile`:

- **Backend** — Docker Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Frontend** — Docker Command: `streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port=$PORT`, with `BACKEND_URL` pointed at the backend's Render URL

Streamlit needs a persistent connection and this agent can take real time per request (it chains multiple tool calls), so a platform built for long-running processes — like Render — is a better fit than a serverless one.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Environment variables

See `.env.example` for the full annotated list, including tuning knobs (`RATE_LIMIT_PER_MINUTE`, `DAILY_REQUEST_CAP`, `MAX_CONCURRENT_AGENT_RUNS`, `CACHE_TTL_SECONDS`, `AGENT_TIMEOUT_SECONDS`, etc.) with their defaults.

## Disclaimer

Generated plans are AI output. Verify prices, operating hours, and travel/visa requirements independently before you travel.

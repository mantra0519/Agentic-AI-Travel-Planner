FROM python:3.12-slim AS build

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable
RUN /opt/venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"


FROM python:3.12-slim AS runtime

RUN useradd --create-home --uid 1000 app
ENV PATH="/opt/venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    PYTHONUNBUFFERED=1 \
    CHECKPOINT_URL=sqlite:///state/checkpoints.db \
    USAGE_DB_PATH=state/usage.db \
    LOG_DIR=state/logs

WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/fastembed /opt/fastembed
COPY models/guard/model.int8.onnx models/guard/tokenizer.json models/guard/guard.json ./models/guard/
COPY data/rag/chunks.parquet data/rag/embeddings.npy ./data/rag/
COPY evals/golden.yaml ./evals/golden.yaml
COPY evals/cassettes/ ./evals/cassettes/
RUN mkdir -p state output && chown -R app:app state output

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')"
CMD ["sh", "-c", "uvicorn travel_planner.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

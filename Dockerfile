FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable

COPY models/guard/model.int8.onnx models/guard/tokenizer.json models/guard/guard.json ./models/guard/
COPY data/rag/chunks.parquet data/rag/embeddings.npy ./data/rag/
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
COPY streamlit_app.py ./

EXPOSE 8000 8501

CMD ["sh", "-c", "uvicorn travel_planner.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

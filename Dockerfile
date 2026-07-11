FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt setup.py pyproject.toml README.md ./
COPY agent/ ./agent/
COPY config/ ./config/
COPY exception/ ./exception/
COPY logger/ ./logger/
COPY prompt_library/ ./prompt_library/
COPY tools/ ./tools/
COPY utils/ ./utils/
COPY main.py streamlit_app.py ./

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000 8501

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

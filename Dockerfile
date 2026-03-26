FROM python:3.12-slim AS base

WORKDIR /app

# System deps only — no build tools needed for wheels
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps (slim — API only, no xgboost/catboost/jupyter)
COPY requirements.api.txt .
RUN pip install --no-cache-dir -r requirements.api.txt

# Copy app code
COPY src/ src/

# Copy model artifacts
COPY models/ models/

# Copy static frontend
COPY src/api/static/ src/api/static/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

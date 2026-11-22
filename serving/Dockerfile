# Production-grade Dockerfile for Bank of India APP Fraud Detection Engine
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR="/app/model" \
    NPA_MODEL_DIR="/app/npa_model" \
    NPA_ENABLED="true"

WORKDIR /app

# Install system dependencies (libgomp1 is strictly required by LightGBM C++ OpenMP runtime)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source and read-only approved model bundles
COPY schema.py predictor.py main.py npa_adapter.py npa_schema.py npa_router.py ./
COPY model/ ./model/
COPY npa_model/ ./npa_model/

# Harden container runtime: non-root user and read-only bundled model artifacts
RUN addgroup --system appgroup && \
    adduser --system --ingroup appgroup --no-create-home appuser && \
    chown -R appuser:appgroup /app && \
    chmod -R a-w /app/model /app/npa_model

USER appuser

# Expose standard FastAPI port
EXPOSE 8000

# Docker healthcheck
HEALTHCHECK --interval=20s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start Uvicorn ASGI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

# =============================================================================
# Multi-stage production Dockerfile
# Stage 1: Builder – install dependencies into a virtual environment
# Stage 2: Runtime – copy only the venv and app code into a slim image
# =============================================================================

# ---- Stage 1: Build ----
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build essentials for packages with C extensions (XGBoost, scipy)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create and activate a virtual environment in /opt/venv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy and install dependencies (leverages Docker layer cache)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---- Stage 2: Runtime ----
FROM python:3.11-slim AS runtime

LABEL maintainer="MLOps Team"
LABEL version="1.0.0"
LABEL description="Customer Churn & LTV Prediction API"

WORKDIR /app

# Install runtime-only system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONPATH="/app"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Copy application source
COPY src/ ./src/
COPY config/ ./config/

# Copy model artifacts (must be built before Docker build)
COPY models/ ./models/

# Create directories that may be needed at runtime
RUN mkdir -p data/processed monitoring/reports mlruns

# Non-root user for security
RUN groupadd -r appuser && useradd -r -g appuser appuser
RUN chown -R appuser:appuser /app
USER appuser

# Health check (calls the /health endpoint)
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

EXPOSE 8000

# Launch Uvicorn with 2 workers for production throughput
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--log-level", "info"]

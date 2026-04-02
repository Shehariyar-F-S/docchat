# ============================================================
# Stage 1: Dependencies
# ============================================================
FROM python:3.11-slim AS dependencies

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libpq-dev \
        poppler-utils \
        tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ============================================================
# Stage 2: Development
# ============================================================
FROM python:3.11-slim AS development

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=development \
    DEBUG=true

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        poppler-utils tesseract-ocr curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=dependencies /install /usr/local
COPY . .

RUN adduser --disabled-password --gecos "" appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]


# ============================================================
# Stage 3: Test
# ============================================================
FROM development AS test

USER root
RUN pip install --no-cache-dir pytest pytest-asyncio httpx
USER appuser

CMD ["pytest", "tests/", "-v", "--tb=short"]


# ============================================================
# Stage 4: Production
# ============================================================
FROM python:3.11-slim AS production

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    DEBUG=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        poppler-utils tesseract-ocr curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=dependencies /install /usr/local
COPY app/ ./app/

RUN adduser --disabled-password --gecos "" --uid 1001 appuser \
    && chown -R appuser:appuser /app

USER appuser

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--no-access-log"]

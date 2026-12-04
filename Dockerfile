# Stage 1: Deterministic React + TypeScript dashboard build
FROM node:22.15.0-slim AS dashboard-builder

WORKDIR /dashboard
COPY src/dashboard/package.json src/dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund --fetch-retries=5 --fetch-retry-mintimeout=20000
COPY src/dashboard/ ./
RUN npm run build

# Stage 2: Pinned Python 3.12 runtime, test suite, and benchmark evaluation
FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.lock ./
RUN pip install --retries 10 --timeout 120 --no-deps -r requirements.lock

COPY src ./src
COPY tests ./tests
COPY README.md SUBMISSION.md ./
COPY --from=dashboard-builder /dashboard/dist ./src/dashboard/dist

EXPOSE 8000

CMD ["sh", "-c", "python -m pytest -q && python -m aegismm.main evaluate --output-dir /tmp/aegismm_reports"]

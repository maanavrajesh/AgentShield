# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1 — resolve dependencies and install the package into a venv.
#
# The whole ml/ directory is copied before `pip install` on purpose:
# pyproject.toml declares `readme = "README.md"`, so a partial copy would break
# the build whenever that file is absent. The fallback below keeps the image
# buildable without ever editing pyproject.toml.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS build

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /src

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY . /src
RUN if [ ! -f README.md ]; then printf '# agentshield-ml\n' > README.md; fi \
 && pip install --no-cache-dir .

# ---------------------------------------------------------------------------
# Stage 2 — slim non-root runtime serving the FastAPI scorer.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}"

# Model artifacts are produced by training on the host and bind-mounted at
# /app/data, so these point into the mount rather than into the image.
ENV AGENTSHIELD_MODEL_PATH=/app/data/processed/models/best_model.joblib \
    AGENTSHIELD_PREPROCESSOR_PATH=/app/data/processed/features/preprocessing_pipeline.joblib \
    AGENTSHIELD_FEATURE_IMPORTANCE_PATH=/app/data/processed/models/feature_importance.csv

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin agentshield

COPY --from=build /opt/venv /opt/venv

WORKDIR /app
RUN mkdir -p /app/data && chown -R agentshield:agentshield /app

USER agentshield

EXPOSE 8081

# Scoring is CPU-bound scikit-learn inference behind a synchronous endpoint, so
# a single worker serializes on the GIL: measured throughput is ~25 req/s at
# concurrency 1 and *falls* to ~17 req/s at concurrency 20. Workers are separate
# processes, so they scale past that. Each one loads its own copy of the model,
# so raise this against available memory rather than blindly matching cores.
ENV AGENTSHIELD_ML_WORKERS=4

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8081/health', timeout=4)"]

CMD ["sh", "-c", "exec uvicorn agentshield_ml.service:app --host 0.0.0.0 --port 8081 --workers \"${AGENTSHIELD_ML_WORKERS}\""]

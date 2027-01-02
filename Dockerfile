# The web tool in one container (Phase 5, step 5.2). Build from the repository root:
#     docker build -t office-adviser .
#     docker run --rm -p 8080:8080 office-adviser          # then open http://localhost:8080/docs
# What goes in is listed in .dockerignore: code, the two models, prices and limits. No dataset, no EnergyPlus, no test.
ARG BASE=python:3.13.18-slim-trixie
FROM ${BASE}

# libgomp1: needed by LightGBM and XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY web/backend/container.txt /tmp/container.txt
# PyTorch without graphics-card files: about 0.2 GB to load instead of 3 GB, same predictions on a processor
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --no-deps --index-url ${TORCH_INDEX} torch==2.15.0 \
 && pip install --no-cache-dir -r /tmp/container.txt \
 && pip check \
 && pip uninstall -y pip && rm /tmp/container.txt

COPY . .
# compile once, as root; the running program may not write anything in /app
RUN python -m compileall -q optimiser surrogate simulation web && useradd --uid 10001 --no-create-home tool

ENV PYTHONPATH=/app:/app/simulation PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp PORT=8080 SEARCH_WORKERS=2
USER 10001
EXPOSE 8080
HEALTHCHECK --start-period=60s --interval=30s --timeout=5s \
  CMD ["python", "-c", "import os, urllib.request as u; u.urlopen(f\"http://127.0.0.1:{os.environ['PORT']}/health\", timeout=4)"]
# one process: the searches have their own workers. Cloud Run sets PORT
CMD ["sh", "-c", "exec python -m uvicorn web.backend.app:app --host 0.0.0.0 --port ${PORT} --no-server-header"]

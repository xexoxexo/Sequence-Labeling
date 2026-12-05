# Citra layanan inferensi (CPU). Model TIDAK dibakar ke citra: mount direktori artefak ke /models.
#   docker build -t panji-event:0.1.0 .
#   docker run --rm -p 8000:8000 -v "$PWD/runs/<run>/best_model:/models/best_model:ro" panji-event:0.1.0
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PANJI_MODEL_DIR=/models/best_model

WORKDIR /app
COPY pyproject.toml README.md constraints-tested.txt ./
COPY src ./src

# torch versi CPU (jauh lebih kecil daripada build CUDA bawaan PyPI)
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1" \
 && pip install ".[transformer,serve]"

# jalankan sebagai pengguna non-root
RUN useradd --create-home --uid 10001 appuser && mkdir -p /models && chown appuser /models
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "panji_event.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]

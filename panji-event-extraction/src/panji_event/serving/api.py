"""API inferensi FastAPI.

Jalankan: `PANJI_MODEL_DIR=/path/model uvicorn panji_event.serving.api:app --host 0.0.0.0 --port 8000`

Variabel lingkungan:
  PANJI_MODEL_DIR   direktori artefak model (berisi manifest.json)
  PANJI_MAX_CHARS   batas panjang teks per request (default 5000)
  PANJI_LOG_LEVEL   level log (default INFO)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from panji_event import __version__
from panji_event.pipeline import EventExtractor
from panji_event.utils import configure_logging

log = logging.getLogger("panji_event.api")
MAX_CHARS = int(os.getenv("PANJI_MAX_CHARS", "5000"))


class ExtractRequest(BaseModel):
    text: str = Field(
        ..., min_length=1, max_length=MAX_CHARS, description="Teks Panji (satu atau banyak kalimat)"
    )


class EventOut(BaseModel):
    type: str
    trigger: str
    arguments: dict[str, str | list[str]]


class SentenceOut(BaseModel):
    sentence: str
    events: list[EventOut]


class ExtractResponse(BaseModel):
    sentences: list[SentenceOut]
    n_events: int
    model_kind: str
    latency_ms: float


def create_app(model_dir: str | None = None) -> FastAPI:
    directory = model_dir or os.getenv("PANJI_MODEL_DIR")
    lock = threading.Lock()  # inferensi dibuat serial: aman untuk model torch maupun CRF

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(os.getenv("PANJI_LOG_LEVEL", "INFO"))
        app.state.extractor = None
        if directory:
            # gagal cepat bila artefak rusak/tidak ada: lebih baik gagal start daripada melayani 503 diam-diam
            app.state.extractor = EventExtractor.load(directory)
            log.info("model dimuat dari %s (kind=%s)", directory, app.state.extractor.kind)
        else:
            log.warning("PANJI_MODEL_DIR tidak diset; /v1/extract akan menjawab 503")
        yield

    app = FastAPI(title="Panji Event Extraction", version=__version__, lifespan=lifespan)

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, object]:
        """Liveness: proses hidup."""
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["ops"])
    def ready() -> dict[str, object]:
        """Readiness: model sudah termuat."""
        if app.state.extractor is None:
            raise HTTPException(status_code=503, detail="model belum dimuat")
        return {"status": "ready", "model_kind": app.state.extractor.kind}

    @app.post("/v1/extract", response_model=ExtractResponse, tags=["inference"])
    def extract(req: ExtractRequest) -> ExtractResponse:
        extractor: EventExtractor | None = app.state.extractor
        if extractor is None:
            raise HTTPException(status_code=503, detail="model belum dimuat")
        t0 = time.perf_counter()
        with lock:
            sentences = extractor.extract(req.text)
        ms = (time.perf_counter() - t0) * 1000
        n = sum(len(s["events"]) for s in sentences)
        log.info(
            "extract chars=%d sentences=%d events=%d latency_ms=%.1f", len(req.text), len(sentences), n, ms
        )
        return ExtractResponse(
            sentences=sentences, n_events=n, model_kind=extractor.kind, latency_ms=round(ms, 2)
        )

    return app


app = create_app()

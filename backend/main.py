"""
backend/main.py
---------------
Insider Threat Detection — FastAPI Backend
==========================================

Endpoints
---------
  GET  /           → service banner + available routes
  GET  /health     → model + service liveness check
  GET  /metadata   → model training metadata (from .meta.json sidecar)
  GET  /stats      → lifetime scoring statistics (total / HIGH / NORMAL)
  POST /analyze    → score a **single** user-activity record
  POST /batch      → score a **list** of user-activity records in one call
  POST /retrain    → re-runs the training pipeline + hot-reloads the model

Design notes
------------
- The `ThreatModel` class (data_engine/model.py) owns all ML logic.
  This layer is intentionally thin: validate → delegate → respond.
- The sklearn Pipeline (StandardScaler → IsolationForest) is loaded
  once at startup via the `lifespan` context manager and kept in
  `_state` for the lifetime of the process.
- Every request gets a unique `X-Request-ID` header so logs are
  traceable end-to-end, and an `X-Process-Time` header (milliseconds).
- Rate limits: /analyze → 100/min, /batch → 500/min (configurable via .env).
- Each scored record is appended to logs/requests.jsonl via a rotating handler.
- SHAP feature contributions are computed for HIGH-risk records only.

Run
---
    uvicorn backend.main:app --reload
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# Load .env (no-op if file is missing)
load_dotenv()

# ---------------------------------------------------------------------------
# Path hygiene — allow importing from data_engine without installing it
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data_engine.model import FEATURE_COLUMNS, RISK_THRESHOLD, ThreatModel  # noqa: E402

# ---------------------------------------------------------------------------
# Config from environment
# ---------------------------------------------------------------------------
_ALLOW_ORIGINS_RAW  = os.getenv("ALLOW_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
ALLOW_ORIGINS       = [o.strip() for o in _ALLOW_ORIGINS_RAW.split(",") if o.strip()]
ANALYZE_RATE_LIMIT  = os.getenv("ANALYZE_RATE_LIMIT", "100/minute")
BATCH_RATE_LIMIT    = os.getenv("BATCH_RATE_LIMIT",   "500/minute")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("insider_threat.api")

# Rotating JSONL request log
_LOG_DIR = _ROOT / "logs"
_LOG_DIR.mkdir(exist_ok=True)
_req_handler = logging.handlers.RotatingFileHandler(
    _LOG_DIR / "requests.jsonl",
    maxBytes=10 * 1024 * 1024,   # 10 MB per file
    backupCount=5,
    encoding="utf-8",
)
_req_handler.setFormatter(logging.Formatter("%(message)s"))
_request_logger = logging.getLogger("insider_threat.requests")
_request_logger.addHandler(_req_handler)
_request_logger.propagate = False  # don't double-print to console

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_PATH = _ROOT / "data_engine" / "model.pkl"
META_PATH  = MODEL_PATH.with_suffix(".meta.json")

# ---------------------------------------------------------------------------
# App-level state  (populated once at startup)
# ---------------------------------------------------------------------------
_state: dict[str, Any] = {}
_stats: dict[str, int] = {"total": 0, "high": 0, "normal": 0}

# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address, default_limits=[])


# ---------------------------------------------------------------------------
# Lifespan — load/unload the model around the server's lifetime
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up resources on startup; release cleanly on shutdown."""
    logger.info("🚀 Starting Insider Threat Detection API …")
    logger.info("   Model path    : %s", MODEL_PATH)
    logger.info("   CORS origins  : %s", ALLOW_ORIGINS)
    logger.info("   Rate limits   : analyze=%s  batch=%s", ANALYZE_RATE_LIMIT, BATCH_RATE_LIMIT)

    if not MODEL_PATH.exists():
        logger.critical(
            "model.pkl not found at %s — run train_pipeline.py first.", MODEL_PATH
        )
        raise RuntimeError(f"Model artefact missing: {MODEL_PATH}")

    tm = ThreatModel()
    tm.load_model(MODEL_PATH)
    _state["threat_model"] = tm

    if META_PATH.exists():
        _state["metadata"] = json.loads(META_PATH.read_text(encoding="utf-8"))
        logger.info("📄 Model metadata loaded from sidecar")
    else:
        _state["metadata"] = {}
        logger.warning("No .meta.json sidecar found — /metadata will return empty.")

    logger.info("✅ API ready — listening for requests")
    yield

    _state.clear()
    logger.info("🛑 Server shut down — state cleared")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Insider Threat Detection API",
    description=(
        "Real-time anomaly scoring for user-activity records.\n\n"
        "Powered by a **StandardScaler → IsolationForest** sklearn Pipeline "
        "trained on synthetic activity logs.  Scores above `0.0` are flagged "
        "as **HIGH** risk.  HIGH-risk records include SHAP feature contributions."
    ),
    version="2.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOW_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Middlewares
# ---------------------------------------------------------------------------

@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    """Attaches a short UUID to every request for end-to-end traceability."""
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.middleware("http")
async def add_process_time(request: Request, call_next):
    """Measures end-to-end processing time and attaches it as a response header."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time"] = f"{elapsed_ms:.2f}ms"
    return response


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ActivityRecord(BaseModel):
    """A single user-session observation to be scored."""

    login_hour:       Annotated[int,   Field(..., ge=0,   le=23,  description="Hour of login (0–23, 24 h clock)")]
    files_accessed:   Annotated[int,   Field(..., ge=0,   le=200, description="Number of unique files opened")]
    data_download_mb: Annotated[float, Field(..., ge=0.0,         description="Data downloaded in megabytes")]
    device_change:    Annotated[Literal[0, 1], Field(...,         description="1 = new device since last session")]
    ip_change:        Annotated[Literal[0, 1], Field(...,         description="1 = new IP address since last session")]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "summary": "High-risk record (off-hours, massive download)",
                    "value": {
                        "login_hour": 2,
                        "files_accessed": 180,
                        "data_download_mb": 920.0,
                        "device_change": 1,
                        "ip_change": 1,
                    },
                },
                {
                    "summary": "Normal record",
                    "value": {
                        "login_hour": 10,
                        "files_accessed": 15,
                        "data_download_mb": 40.0,
                        "device_change": 0,
                        "ip_change": 0,
                    },
                },
            ]
        }
    }


class AnalysisResponse(BaseModel):
    """Risk assessment for a single activity record."""
    risk_score:            float                     = Field(..., description="Anomaly score — higher means more suspicious")
    risk_level:            Literal["HIGH", "NORMAL"] = Field(..., description="Categorical risk label")
    message:               str                       = Field(..., description="Human-readable verdict")
    feature_contributions: Optional[dict[str, float]] = Field(
        None,
        description="SHAP per-feature contributions (present only for HIGH-risk records)",
    )


class BatchRequest(BaseModel):
    """A list of activity records to score in a single call."""
    records: list[ActivityRecord] = Field(..., min_length=1, max_length=500)


class BatchResponseItem(AnalysisResponse):
    """AnalysisResponse with the original record index attached."""
    index: int = Field(..., description="Zero-based index of the record in the request list")


class BatchResponse(BaseModel):
    total:   int                   = Field(..., description="Total records scored")
    high:    int                   = Field(..., description="Number flagged HIGH risk")
    normal:  int                   = Field(..., description="Number assessed NORMAL")
    results: list[BatchResponseItem]


class HealthResponse(BaseModel):
    status:        Literal["ok", "degraded"]
    model_loaded:  bool
    model_path:    str
    api_version:   str


class StatsResponse(BaseModel):
    """Aggregate scoring statistics accumulated since server start."""
    total:     int   = Field(..., description="Total records scored since server start")
    high:      int   = Field(..., description="Records flagged HIGH risk")
    normal:    int   = Field(..., description="Records assessed NORMAL")
    high_rate: float = Field(..., description="Fraction of HIGH-risk results (0–1)")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_model() -> ThreatModel:
    """Return the loaded ThreatModel or raise 503."""
    tm: ThreatModel | None = _state.get("threat_model")
    if tm is None or not tm.is_trained:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Restart the server or run train_pipeline.py.",
        )
    return tm


def _score_record(
    tm: ThreatModel, record: ActivityRecord
) -> tuple[float, str, Optional[dict[str, float]]]:
    """
    Score one ActivityRecord.

    Returns
    -------
    (risk_score, risk_level, feature_contributions | None)
    SHAP contributions are computed only when risk_level == "HIGH".
    """
    df    = pd.DataFrame([record.model_dump()], columns=FEATURE_COLUMNS)
    score = float(tm.predict(df)[0])
    level = "HIGH" if score > RISK_THRESHOLD else "NORMAL"

    contribs: Optional[dict[str, float]] = None
    if level == "HIGH":
        try:
            contribs = tm.explain(df)[0]
        except Exception as exc:
            logger.warning("SHAP explain failed (non-fatal): %s", exc)

    return round(score, 4), level, contribs


def _verdict_message(risk_level: str) -> str:
    return (
        "⚠️  High-risk activity detected — immediate review recommended."
        if risk_level == "HIGH"
        else "✅ Activity appears normal."
    )


def _log_request(
    request_id: str,
    endpoint: str,
    payload: dict,
    score: float,
    level: str,
) -> None:
    """Append a structured JSON line to the rotating request log."""
    record = {
        "request_id": request_id,
        "endpoint":   endpoint,
        "payload":    payload,
        "risk_score": score,
        "risk_level": level,
        "timestamp":  time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _request_logger.info(json.dumps(record))


# ---------------------------------------------------------------------------
# Routes — General
# ---------------------------------------------------------------------------

@app.get("/", tags=["General"], summary="Service banner")
def home():
    """Returns a quick-reference banner confirming the API is reachable."""
    return {
        "service":     "Insider Threat Detection API",
        "version":     app.version,
        "status":      "running",
        "endpoints": {
            "docs":     "/docs",
            "health":   "/health",
            "metadata": "/metadata",
            "stats":    "/stats",
            "analyze":  "POST /analyze",
            "batch":    "POST /batch",
            "retrain":  "POST /retrain",
        },
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    tags=["General"],
    summary="Liveness check",
)
def health():
    """Verifies that the model is loaded and the service is healthy."""
    tm: ThreatModel | None = _state.get("threat_model")
    model_loaded = tm is not None and tm.is_trained
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_path=str(MODEL_PATH),
        api_version=app.version,
    )


@app.get(
    "/metadata",
    tags=["General"],
    summary="Model training metadata",
)
def metadata():
    """
    Returns the metadata sidecar written by `train_pipeline.py`,
    including training timestamp, sample count, and hyperparameters.
    """
    meta = _state.get("metadata", {})
    if not meta:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No metadata sidecar found. Re-train the model to generate one.",
        )
    return meta


@app.get(
    "/stats",
    response_model=StatsResponse,
    status_code=status.HTTP_200_OK,
    tags=["General"],
    summary="Lifetime scoring statistics",
)
def stats():
    """Returns aggregate counts of scored records accumulated since server start."""
    total = _stats["total"]
    high  = _stats["high"]
    return StatsResponse(
        total=total,
        high=high,
        normal=_stats["normal"],
        high_rate=round(high / total, 4) if total > 0 else 0.0,
    )


@app.post(
    "/retrain",
    status_code=status.HTTP_200_OK,
    tags=["General"],
    summary="Retrain and hot-reload the threat model",
)
def retrain(request: Request):
    """
    Re-runs the training pipeline on the existing `activity_logs.csv`,
    saves the new model artefact, then hot-reloads it — **no server restart needed**.
    """
    data_path = _ROOT / "data_engine" / "activity_logs.csv"
    if not data_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training data not found at {data_path}. Run generator.py first.",
        )

    rid = getattr(request.state, "request_id", "?")
    logger.info("[%s] 🔄 Retrain requested", rid)

    try:
        from data_engine.train_pipeline import run_pipeline  # noqa: PLC0415

        run_pipeline(
            data_path=data_path,
            model_path=MODEL_PATH,
            contamination=0.1,
            n_estimators=100,
        )

        # Hot-reload — no restart required
        tm = ThreatModel()
        tm.load_model(MODEL_PATH)
        _state["threat_model"] = tm

        if META_PATH.exists():
            _state["metadata"] = json.loads(META_PATH.read_text(encoding="utf-8"))

    except Exception as exc:
        logger.exception("[%s] Retrain failed", rid)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrain failed: {exc}",
        ) from exc

    logger.info("[%s] ✅ Model retrained and hot-reloaded", rid)
    return {
        "status":     "ok",
        "message":    "Model retrained and reloaded successfully.",
        "model_path": str(MODEL_PATH),
    }


# ---------------------------------------------------------------------------
# Routes — Analysis
# ---------------------------------------------------------------------------

@app.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Analysis"],
    summary="Score a single activity record",
)
@limiter.limit(ANALYZE_RATE_LIMIT)
def analyze(activity: ActivityRecord, request: Request):
    """
    Score **one** user-activity record.

    - Returns a `risk_score` (float) and a `risk_level` (`HIGH` | `NORMAL`).
    - Scores above `0.0` are flagged as **HIGH** risk.
    - On **HIGH** risk, `feature_contributions` will contain SHAP values per feature.
    - For bulk scoring, prefer **POST /batch** to reduce round-trips.
    """
    tm = _require_model()

    try:
        risk_score, risk_level, contribs = _score_record(tm, activity)
    except Exception as exc:
        logger.exception(
            "[%s] Scoring failed | payload=%s",
            request.state.request_id,
            activity.model_dump(),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring error: {exc}",
        ) from exc

    # Update global stats
    _stats["total"] += 1
    _stats[risk_level.lower()] += 1

    logger.info(
        "[%s] /analyze | score=%.4f level=%s",
        request.state.request_id, risk_score, risk_level,
    )
    _log_request(
        request.state.request_id, "/analyze",
        activity.model_dump(), risk_score, risk_level,
    )

    return AnalysisResponse(
        risk_score=risk_score,
        risk_level=risk_level,
        message=_verdict_message(risk_level),
        feature_contributions=contribs,
    )


@app.post(
    "/batch",
    response_model=BatchResponse,
    status_code=status.HTTP_200_OK,
    tags=["Analysis"],
    summary="Score a batch of activity records",
)
@limiter.limit(BATCH_RATE_LIMIT)
def batch_analyze(body: BatchRequest, request: Request):
    """
    Score **multiple** user-activity records in a single request (up to 500).

    The response includes:
    - Per-record results (index, score, level, message)
    - Aggregate counts (`total`, `high`, `normal`)

    Ideal for periodic bulk-review workflows or replaying historical logs.
    Note: SHAP contributions are **not** included in batch responses.
    """
    tm = _require_model()
    results: list[BatchResponseItem] = []

    try:
        df = pd.DataFrame(
            [r.model_dump() for r in body.records],
            columns=FEATURE_COLUMNS,
        )
        scores = tm.predict(df)
    except Exception as exc:
        logger.exception("[%s] Batch scoring failed", request.state.request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch scoring error: {exc}",
        ) from exc

    for i, score in enumerate(scores):
        risk_score = round(float(score), 4)
        risk_level = "HIGH" if risk_score > RISK_THRESHOLD else "NORMAL"
        results.append(BatchResponseItem(
            index=i,
            risk_score=risk_score,
            risk_level=risk_level,
            message=_verdict_message(risk_level),
        ))

    high_count = sum(1 for r in results if r.risk_level == "HIGH")

    # Update global stats
    _stats["total"]  += len(results)
    _stats["high"]   += high_count
    _stats["normal"] += len(results) - high_count

    logger.info(
        "[%s] /batch | records=%d high=%d normal=%d",
        request.state.request_id, len(results), high_count, len(results) - high_count,
    )

    return BatchResponse(
        total=len(results),
        high=high_count,
        normal=len(results) - high_count,
        results=results,
    )
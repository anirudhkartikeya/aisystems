"""service/app.py - SEE YOU COMING as a web service (FastAPI + ONNX Runtime + Prometheus metrics).

Run (from the project folder):
    uvicorn service.app:app --host 0.0.0.0 --port 8000
then open http://localhost:8000/docs for the interactive API page.

Endpoints
    GET  /health      is it up, which models (with SHA-256), uptime
    GET  /info        what the models expect and return
    POST /predict     people's past positions -> where they will be in the next 3.2 s (LSTM v3 or constant velocity)
    POST /detect      a camera picture -> the people YOLO finds (boxes, confidence, feet point)
    GET  /metrics     Prometheus metrics (scraped by deploy/prometheus.yml, shown in Grafana)

Metrics (all names start with syc_)
    syc_requests_total{endpoint,status}           requests and errors
    syc_request_seconds{endpoint}                 latency of the whole request (histogram -> p50 / p95 / p99)
    syc_model_seconds{model}                      time inside the ONNX network only
    syc_people_per_request                        batch size of /predict
    syc_predictions_total{source}                 lstm / cv / cv_fallback / motion_gate - how often each path answers
    syc_wobbling_total                            people flagged as wobbling (the car would wait for them)
    syc_prediction_speed_mps                      predicted walking speed (a drift monitor: a shift means the input changed)
    syc_detections_per_image                      people found per picture
    syc_detection_confidence                      YOLO confidence of each box (a drift monitor for the camera)
    syc_model_info{...}                           model file names and hashes
    syc_guardrail_total{kind}                     guardrail actions: rejected_input, out_of_range_input,
                                                  lstm_output_fallback, rate_limited, picture_too_large

Guardrails (thresholds in predictor.py)
    refused (422): positions over 10 km from the origin, histories over 30 s or with a gap over 5 s, malformed input
    answered with constant velocity + a warning: faster than a running pedestrian (3 m/s), a track jump over 2 m,
        or an LSTM answer that is non-finite, faster than 4 m/s or over 6 m from constant velocity
    429: more than RATE_LIMIT requests per second from one client (default 60, bursts up to twice that)
    413: more than 64 people, a picture over 8 MB or larger than 4096 px on a side
"""
import math
import os
import time
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, Info, generate_latest
from pydantic import BaseModel, Field

try:
    from .predictor import PersonDetector, PictureTooLarge, TrajectoryPredictor
except ImportError:                                   # run as a plain script from inside service/
    from predictor import PersonDetector, PictureTooLarge, TrajectoryPredictor

VERSION = "1.0.0"
MAX_PEOPLE = int(os.environ.get("MAX_PEOPLE", "64"))
MAX_IMAGE_MB = float(os.environ.get("MAX_IMAGE_MB", "8"))
RATE_LIMIT = float(os.environ.get("RATE_LIMIT", "60"))        # requests per second per client (0 = off)

REQUESTS = Counter("syc_requests_total", "Requests by endpoint and HTTP status", ["endpoint", "status"])
LATENCY = Histogram("syc_request_seconds", "Whole-request latency", ["endpoint"],
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
MODEL_TIME = Histogram("syc_model_seconds", "Time inside the ONNX network", ["model"],
                       buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
BATCH = Histogram("syc_people_per_request", "People per /predict request", buckets=(1, 2, 3, 5, 8, 13, 21, 34, 64))
SOURCES = Counter("syc_predictions_total", "Which path answered", ["source"])
WOBBLE = Counter("syc_wobbling_total", "People flagged as wobbling")
SPEED = Histogram("syc_prediction_speed_mps", "Predicted mean speed over the horizon",
                  buckets=(0.05, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0))
DETECTIONS = Histogram("syc_detections_per_image", "People found per picture", buckets=(0, 1, 2, 3, 5, 8, 13, 21))
DET_CONF = Histogram("syc_detection_confidence", "YOLO confidence per box",
                     buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
UP_SINCE = Gauge("syc_start_time_seconds", "Unix time the service started")
MODEL_INFO = Info("syc_model", "Model files and hashes")
GUARD = Counter("syc_guardrail_total", "Guardrail actions", ["kind"])

app = FastAPI(title="SEE YOU COMING - pedestrian prediction service", version=VERSION,
              description="Predicts where pedestrians will walk (LSTM v3 or constant velocity, with the motion "
                          "gate and wobble flag) and finds people in camera pictures (YOLO11n). "
                          "Trained and tested in simulation only.")
STATE = {}


@app.on_event("startup")
def load_models():
    STATE["started"] = time.time()
    UP_SINCE.set(STATE["started"])
    STATE["predictor"] = TrajectoryPredictor(threads=int(os.environ.get("ORT_THREADS", "1")))
    try:
        STATE["detector"] = PersonDetector()
    except Exception as e:                            # the service still predicts without the detector
        STATE["detector"] = None
        STATE["detector_error"] = f"{type(e).__name__}: {e}"
    p, d = STATE["predictor"], STATE["detector"]
    MODEL_INFO.info({"lstm": p.info()["model"], "lstm_sha256": p.sha256[:16],
                     "yolo": d.info()["model"] if d else "not loaded",
                     "yolo_sha256": d.sha256[:16] if d else "-", "version": VERSION})


@app.exception_handler(RequestValidationError)
async def _count_rejected(request: Request, exc: RequestValidationError):
    """Malformed requests (wrong types, missing fields, too few points): counted, then FastAPI's usual 422."""
    GUARD.labels("rejected_input").inc()
    return await request_validation_exception_handler(request, exc)


_BUCKETS = {}                                         # client -> (tokens, last time): a token bucket each


def _allowed(client):
    """Token bucket: RATE_LIMIT requests per second, bursts up to twice that."""
    if RATE_LIMIT <= 0:
        return True
    now = time.monotonic()
    tokens, last = _BUCKETS.get(client, (2 * RATE_LIMIT, now))
    tokens = min(2 * RATE_LIMIT, tokens + (now - last) * RATE_LIMIT)
    ok = tokens >= 1.0
    _BUCKETS[client] = (tokens - 1.0 if ok else tokens, now)
    if len(_BUCKETS) > 10_000:                        # forget idle clients
        for k in [k for k, (_, t) in _BUCKETS.items() if now - t > 60]:
            _BUCKETS.pop(k, None)
    return ok


@app.middleware("http")
async def measure(request: Request, call_next):
    path = request.url.path
    endpoint = path if path in ("/predict", "/detect", "/health", "/info", "/metrics") else "other"
    if endpoint in ("/predict", "/detect") and not _allowed(request.client.host if request.client else "?"):
        GUARD.labels("rate_limited").inc()
        REQUESTS.labels(endpoint, "429").inc()
        return JSONResponse({"detail": f"too many requests: at most {RATE_LIMIT:g} per second per client"},
                            status_code=429, headers={"Retry-After": "1"})
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        REQUESTS.labels(endpoint, "500").inc()
        raise
    if endpoint != "/metrics":
        LATENCY.labels(endpoint).observe(time.perf_counter() - t0)
    REQUESTS.labels(endpoint, str(response.status_code)).inc()
    return response


# ------------------------------------------------------------------ request / response shapes
class Person(BaseModel):
    id: Optional[str] = Field(None, description="any label, returned unchanged")
    history: List[List[float]] = Field(..., description="[[t, x, y], ...] oldest first; seconds and metres. "
                                                        "2.8 s needed for the LSTM", min_length=2, max_length=400)
    context: Optional[List[List[float]]] = Field(None, description="optional 7 x 33 raw context rows "
                                                                   "(lstm_features.NAMES); else the training average")


class PredictRequest(BaseModel):
    people: List[Person] = Field(..., min_length=1)
    brain: str = Field("lstm", description="'lstm' or 'cv' (constant velocity)")
    motion_gate: bool = Field(True, description="people who moved <= 0.25 m in the last 0.5 s stay put")

    model_config = {"json_schema_extra": {"example": {
        "brain": "lstm", "motion_gate": True,
        "people": [{"id": "p1", "history": [[round(0.1 * k, 1), 0.12 * k, 0.0] for k in range(30)]}]}}}


class PersonPrediction(BaseModel):
    id: Optional[str]
    source: str
    context: str
    wobbling: bool
    warnings: List[str] = []
    times: List[float]
    xy: List[List[float]]


class PredictResponse(BaseModel):
    brain: str
    model: str
    predictions: List[PersonPrediction]
    seconds: float


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    p, d = STATE.get("predictor"), STATE.get("detector")
    return {"status": "ok" if p else "loading", "version": VERSION,
            "uptime_s": round(time.time() - STATE.get("started", time.time()), 1),
            "lstm": p.info()["model"] if p else None, "lstm_sha256": p.sha256 if p else None,
            "yolo": d.info()["model"] if d else None, "yolo_sha256": d.sha256 if d else None,
            "yolo_error": STATE.get("detector_error")}


@app.get("/info")
def info():
    p, d = STATE["predictor"], STATE.get("detector")
    return {"predictor": p.info(), "detector": d.info() if d else None,
            "limits": {"max_people": MAX_PEOPLE, "max_image_mb": MAX_IMAGE_MB, "rate_limit_per_s": RATE_LIMIT},
            "note": "Trained and evaluated in a PyBullet town simulation; not validated on real streets."}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if len(req.people) > MAX_PEOPLE:
        GUARD.labels("rejected_input").inc()
        raise HTTPException(413, f"at most {MAX_PEOPLE} people per request")
    if req.brain not in ("lstm", "cv"):
        GUARD.labels("rejected_input").inc()
        raise HTTPException(422, "brain must be 'lstm' or 'cv'")
    t0 = time.perf_counter()
    p = STATE["predictor"]
    try:
        res, calls, model_s = p.predict([x.model_dump() for x in req.people], brain=req.brain,
                                        motion_gate=req.motion_gate)
    except ValueError as e:
        GUARD.labels("rejected_input").inc()
        raise HTTPException(422, str(e))
    if calls:
        MODEL_TIME.labels("lstm").observe(model_s)
    BATCH.observe(len(req.people))
    horizon = p.times[-1]
    for r in res:
        SOURCES.labels(r["source"]).inc()
        if r["source"] == "cv_guardrail":
            GUARD.labels("lstm_output_fallback" if any(w.startswith("the LSTM") for w in r["warnings"]) else "out_of_range_input").inc()
        if r["wobbling"]:
            WOBBLE.inc()
        a, b = r["xy"][0], r["xy"][-1]
        SPEED.observe(math.hypot(b[0] - a[0], b[1] - a[1]) / horizon)
    return {"brain": req.brain, "model": p.info()["model"] if req.brain == "lstm" else "constant velocity",
            "predictions": res, "seconds": round(time.perf_counter() - t0, 5)}


@app.post("/detect")
async def detect(image: UploadFile = File(..., description="a JPEG or PNG camera picture"),
                 conf: float = Query(0.3, ge=0.05, le=0.95, description="YOLO confidence needed for a box")):
    d = STATE.get("detector")
    if d is None:
        raise HTTPException(503, f"detector not loaded: {STATE.get('detector_error')}")
    data = await image.read()
    if len(data) > MAX_IMAGE_MB * 1e6:
        GUARD.labels("picture_too_large").inc()
        raise HTTPException(413, f"picture larger than {MAX_IMAGE_MB} MB")
    t0 = time.perf_counter()
    try:
        out = d.detect(data, conf=conf)
    except PictureTooLarge as e:
        GUARD.labels("picture_too_large").inc()
        raise HTTPException(413, str(e))
    except ValueError as e:
        GUARD.labels("rejected_input").inc()
        raise HTTPException(422, str(e))
    MODEL_TIME.labels("yolo").observe(time.perf_counter() - t0)
    DETECTIONS.observe(len(out["people"]))
    for q in out["people"]:
        DET_CONF.observe(q["confidence"])
    out["seconds"] = round(time.perf_counter() - t0, 4)
    return out


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

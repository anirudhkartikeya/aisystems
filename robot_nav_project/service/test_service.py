"""service/test_service.py - checks the web service end to end (no server needed).

    python -m pytest service/test_service.py -q
"""
import io
import math
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from service.app import app

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def walker(vx=1.2, vy=0.0, n=30, dt=0.1, x0=0.0, y0=0.0):
    return [[round(k * dt, 3), x0 + vx * k * dt, y0 + vy * k * dt] for k in range(n)]


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and len(r["lstm_sha256"]) == 64


def test_info(client):
    r = client.get("/info").json()
    assert r["predictor"]["history_needed_s"] == 2.8 and r["predictor"]["horizon_s"] == 3.2


def test_walker_lstm_goes_forward(client):
    r = client.post("/predict", json={"people": [{"id": "a", "history": walker()}]}).json()
    p = r["predictions"][0]
    assert p["source"] == "lstm" and p["context"] == "training average" and len(p["xy"]) == 9
    end = p["xy"][-1]
    assert end[0] > p["xy"][0][0] + 1.5          # keeps walking forward (1.2 m/s for 3.2 s ~ 3.8 m)


def test_cv_exact(client):
    r = client.post("/predict", json={"brain": "cv", "people": [{"history": walker(vx=1.0)}]}).json()
    p = r["predictions"][0]
    assert p["source"] == "cv"
    assert math.isclose(p["xy"][-1][0] - p["xy"][0][0], 3.2, abs_tol=0.01)


def test_motion_gate_standing(client):
    still = [[k * 0.1, 5.0 + 0.01 * ((-1) ** k), 2.0] for k in range(30)]
    p = client.post("/predict", json={"people": [{"history": still}]}).json()["predictions"][0]
    assert p["source"] == "motion_gate"
    assert all(abs(x - p["xy"][0][0]) < 1e-9 and abs(y - p["xy"][0][1]) < 1e-9 for x, y in p["xy"])


def test_short_history_falls_back(client):
    p = client.post("/predict", json={"people": [{"history": walker(n=10)}]}).json()["predictions"][0]
    assert p["source"] == "cv_fallback"


def test_wobble_flag(client):
    # walks 1 s, stops 0.6 s - unsteady
    h, x = [], 0.0
    for k in range(30):
        t = k * 0.1
        if 1.4 <= t < 2.4:
            x += 0.12
        h.append([round(t, 1), x, 0.0])
    p = client.post("/predict", json={"people": [{"history": h}], "motion_gate": False}).json()["predictions"][0]
    assert p["wobbling"] is True
    p2 = client.post("/predict", json={"people": [{"history": walker()}]}).json()["predictions"][0]
    assert p2["wobbling"] is False


def test_bad_input(client):
    assert client.post("/predict", json={"people": [{"history": [[0, 0, 0]]}]}).status_code == 422
    assert client.post("/predict", json={"people": [{"history": [[0, 0, 0], [0, 1, 1]]}]}).status_code == 422
    assert client.post("/predict", json={"brain": "x", "people": [{"history": walker()}]}).status_code == 422
    bad_ctx = {"history": walker(), "context": [[0.0] * 5]}
    assert client.post("/predict", json={"people": [bad_ctx]}).status_code == 422


def test_batch(client):
    people = [{"id": str(i), "history": walker(vx=0.5 + 0.1 * i, y0=i)} for i in range(10)]
    r = client.post("/predict", json={"people": people}).json()
    assert [p["id"] for p in r["predictions"]] == [str(i) for i in range(10)]


def test_detect(client):
    import cv2
    if client.get("/health").json()["yolo"] is None:
        pytest.skip("YOLO model not present")
    img = np.full((480, 640, 3), 120, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    r = client.post("/detect", files={"image": ("grey.jpg", buf.tobytes(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["width"] == 640
    assert client.post("/detect", files={"image": ("x.jpg", b"not a picture", "image/jpeg")}).status_code == 422


def test_metrics(client):
    client.post("/predict", json={"people": [{"history": walker()}]})
    m = client.get("/metrics").text
    for name in ("syc_requests_total", "syc_request_seconds_bucket", "syc_model_seconds_bucket",
                 "syc_predictions_total", "syc_model_info"):
        assert name in m


# ---------------------------------------------------------------- guardrails
def test_guardrail_refuses_impossible_input(client):
    far = [[0.0, 20000.0, 0.0], [0.1, 20000.1, 0.0]]
    r = client.post("/predict", json={"people": [{"history": far}]})
    assert r.status_code == 422 and "10 km" in r.json()["detail"]
    gap = [[0.0, 0.0, 0.0], [0.1, 0.1, 0.0], [9.0, 1.0, 0.0]]
    r = client.post("/predict", json={"people": [{"history": gap}]})
    assert r.status_code == 422 and "stale" in r.json()["detail"]


def test_guardrail_out_of_range_uses_constant_velocity(client):
    car_speed = walker(vx=10.0)                       # 10 m/s: not a pedestrian
    p = client.post("/predict", json={"people": [{"history": car_speed}]}).json()["predictions"][0]
    assert p["source"] == "cv_guardrail" and "faster than a running pedestrian" in p["warnings"][0]
    jump = walker()[:20] + [[2.0 + 0.1 * k, 5.0 + 0.12 * k, 3.0] for k in range(10)]
    p = client.post("/predict", json={"people": [{"history": jump}]}).json()["predictions"][0]
    assert p["source"] == "cv_guardrail" and any("jumps" in w for w in p["warnings"])
    ok = client.post("/predict", json={"people": [{"history": walker()}]}).json()["predictions"][0]
    assert ok["source"] == "lstm" and ok["warnings"] == []


def test_guardrail_broken_model_output(client):
    from service.app import STATE
    pred = STATE["predictor"]
    real = pred.session.run
    pred.session.run = lambda names, feeds: [np.full((len(feeds["x"]), 8, 2), np.nan, np.float32)]
    try:
        p = client.post("/predict", json={"people": [{"history": walker()}]}).json()["predictions"][0]
    finally:
        pred.session.run = real
    assert p["source"] == "cv_guardrail" and "non-finite" in p["warnings"][0]
    assert all(math.isfinite(v) for pt in p["xy"] for v in pt)


def test_guardrail_rate_limit(client):
    import service.app as svc
    old = svc.RATE_LIMIT
    svc.RATE_LIMIT = 2.0
    svc._BUCKETS.clear()
    try:
        codes = [client.post("/predict", json={"people": [{"history": walker()}]}).status_code for _ in range(10)]
    finally:
        svc.RATE_LIMIT = old
        svc._BUCKETS.clear()
    assert 429 in codes and codes[0] == 200
    assert "syc_guardrail_total" in client.get("/metrics").text

"""service/load_test.py - sends realistic requests to a running service (for the Grafana dashboard and
latency numbers). Uses only the Python standard library.

    python service/load_test.py --url http://localhost:8000 --seconds 60 --rate 20
Prints requests/s and latency p50 / p95 / p99 at the end. Pictures for /detect: --images folder (optional).
"""
import argparse
import glob
import json
import math
import random
import statistics
import time
import urllib.request
import uuid


def person(rng):
    """A random pedestrian: walking, standing, or stop-and-go (wobbling), 2-4 s of history at 10 Hz."""
    kind = rng.choices(["walk", "stand", "wobble"], [0.6, 0.3, 0.1])[0]
    n = rng.randint(20, 40)
    x, y = rng.uniform(-10, 10), rng.uniform(-10, 10)
    h = rng.uniform(-math.pi, math.pi)
    v = rng.uniform(0.8, 1.6)
    out = []
    for k in range(n):
        t = k * 0.1
        if kind == "walk" or (kind == "wobble" and int(t / 0.8) % 2 == 0):
            x += math.cos(h) * v * 0.1
            y += math.sin(h) * v * 0.1
        out.append([round(t, 2), round(x + rng.gauss(0, 0.02), 3), round(y + rng.gauss(0, 0.02), 3)])
    return {"id": kind, "history": out}


def post_json(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read()


def post_image(url, path):
    boundary = uuid.uuid4().hex
    data = open(path, "rb").read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rate", type=float, default=20, help="requests per second (target)")
    ap.add_argument("--images", default=None, help="folder of .jpg pictures: 1 in 10 requests goes to /detect")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pics = sorted(glob.glob(f"{a.images}/*.jpg")) if a.images else []
    lat, errors, t_end = {"predict": [], "detect": []}, 0, time.time() + a.seconds
    while time.time() < t_end:
        t0 = time.perf_counter()
        try:
            if pics and rng.random() < 0.1:
                post_image(a.url + "/detect", rng.choice(pics))
                lat["detect"].append(time.perf_counter() - t0)
            else:
                body = {"people": [person(rng) for _ in range(rng.randint(1, 8))],
                        "brain": rng.choice(["lstm", "lstm", "lstm", "cv"])}
                post_json(a.url + "/predict", body)
                lat["predict"].append(time.perf_counter() - t0)
        except Exception as e:
            errors += 1
            print("error:", e)
        time.sleep(max(0.0, 1.0 / a.rate - (time.perf_counter() - t0)))
    for k, v in lat.items():
        if v:
            v = sorted(v)
            q = lambda p: v[min(len(v) - 1, int(p * len(v)))] * 1000
            print(f"{k}: {len(v)} requests, {len(v) / a.seconds:.1f}/s, "
                  f"p50 {q(0.5):.1f} ms, p95 {q(0.95):.1f} ms, p99 {q(0.99):.1f} ms, mean {statistics.mean(v) * 1000:.1f} ms")
    print("errors:", errors)


if __name__ == "__main__":
    main()

"""Empirical latency / throughput profiling + robustness probe.

Run:  python -m serving.benchmark            (starts its own uvicorn servers)
      python -m serving.benchmark --n 2000 --concurrency 8

Writes artifacts/benchmark.json and artifacts/latency_samples.npz.
Measures:
  1. In-process model latency (no HTTP)               - single row
  2. HTTP /predict, sequential (1 client)             - p50/p95/p99, req/s
  3. HTTP /predict, concurrent (N threads)             - p50/p95/p99, req/s
  4. HTTP /predict/batch at batch sizes 1..1000        - ms per call, records/s
  5. HTTP /predict with model forced into FALLBACK mode
  6. Batch CLI throughput on a 100k-row file
  7. Robustness: status codes for malformed / edge-case payloads
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import numpy as np
import pandas as pd

from src import data_pipeline as C
from src.data_pipeline import load_splits
from serving.app import ModelService


def pct(a) -> dict:
    a = np.asarray(a)
    return {"n": int(len(a)), "mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


@contextmanager
def server(env_extra=None):
    port = free_port()
    env = {**os.environ, **(env_extra or {})}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(port),
                             "--log-level", "warning", "--workers", "1"],
                            cwd=C.ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    try:
        yield url
    finally:
        proc.terminate(); proc.wait(10)


def records(n: int) -> list[dict]:
    _, _, te = load_splits()
    df = te[[C.ID_COL] + C.FEATURES].copy()
    df["TotalCharges"] = df["TotalCharges"].astype(object).where(df["TotalCharges"].notna(), None)
    recs = df.to_dict("records")
    return [recs[i % len(recs)] for i in range(n)]


def timed_post(client, url, payload):
    t0 = time.perf_counter()
    r = client.post(url, json=payload)
    ms = (time.perf_counter() - t0) * 1000
    assert r.status_code == 200, r.text
    return ms


def sequential(url, recs, warmup=50):
    with httpx.Client(timeout=10) as c:
        for r in recs[:warmup]:
            c.post(url + "/predict", json=r)
        t0 = time.perf_counter()
        lat = [timed_post(c, url + "/predict", r) for r in recs]
        wall = time.perf_counter() - t0
    return lat, len(recs) / wall


def concurrent(url, recs, workers):
    clients = [httpx.Client(timeout=10) for _ in range(workers)]
    def job(i):
        return timed_post(clients[i % workers], url + "/predict", recs[i])
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, range(min(50, len(recs)))))  # warm-up
        t0 = time.perf_counter()
        lat = list(ex.map(job, range(len(recs))))
        wall = time.perf_counter() - t0
    for c in clients:
        c.close()
    return lat, len(recs) / wall


ROBUSTNESS = {
    "valid record":                       lambda g: g,
    "missing TotalCharges (null)":        lambda g: {**g, "TotalCharges": None},
    "missing tenure field entirely":      lambda g: {k: v for k, v in g.items() if k != "tenure"},
    "unseen category PaymentMethod":      lambda g: {**g, "PaymentMethod": "Crypto wallet"},
    "extreme MonthlyCharges = 9,999":     lambda g: {**g, "MonthlyCharges": 9999.0, "TotalCharges": 9999.0},
    "tenure = 900 months (out of range)": lambda g: {**g, "tenure": 900, "TotalCharges": 20000.0},
    "negative tenure":                    lambda g: {**g, "tenure": -5},
    "string in numeric field":            lambda g: {**g, "MonthlyCharges": "high"},
    "SeniorCitizen = 7":                  lambda g: {**g, "SeniorCitizen": 7},
    "extra unknown field":                lambda g: {**g, "Age": 40},
    "required categorical missing":       lambda g: {k: v for k, v in g.items() if k != "Contract"},
    "NaN / Infinity literal":             None,   # sent as raw text
    "TotalCharges >> tenure x Monthly":   lambda g: {**g, "tenure": 1, "TotalCharges": 50000.0},
    "empty JSON body":                    lambda g: {},
    "not JSON at all":                    None,
}


def robustness(url):
    from serving.schemas import CustomerFeatures
    good = CustomerFeatures.model_config["json_schema_extra"]["example"]
    rows = []
    with httpx.Client(timeout=10) as c:
        for name, fn in ROBUSTNESS.items():
            if name == "NaN / Infinity literal":
                body = json.dumps({**good, "MonthlyCharges": 0}).replace('"MonthlyCharges": 0', '"MonthlyCharges": Infinity')
                r = c.post(url + "/predict", content=body, headers={"content-type": "application/json"})
            elif name == "not JSON at all":
                r = c.post(url + "/predict", content=b"tenure=5", headers={"content-type": "application/json"})
            else:
                r = c.post(url + "/predict", json=fn(good))
            j = r.json()
            outcome = (f"scored p={j['churn_probability']:.3f}" + (f"; warnings={j['warnings']}" if j.get("warnings") else "")
                       if r.status_code == 200 else f"{j.get('error_code')}: {j['details'][0]['field'] or 'body'} - {j['details'][0]['msg']}")
            rows.append({"case": name, "status": r.status_code, "outcome": outcome})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    out = {"env": {"python": platform.python_version(), "machine": platform.machine(),
                   "cpus": os.cpu_count(), "workers": 1, "n_requests": a.n}}
    recs = records(a.n)

    # 1. in-process model latency
    svc = ModelService()
    df = pd.DataFrame(recs)
    for i in range(50):
        svc.score(df.iloc[[i]])
    inproc = []
    for i in range(1000):
        t0 = time.perf_counter(); svc.score(df.iloc[[i]]); inproc.append((time.perf_counter() - t0) * 1000)
    out["in_process_single_row"] = pct(inproc)

    with server() as url:
        seq, seq_rps = sequential(url, recs)
        out["http_sequential"] = {**pct(seq), "throughput_rps": round(seq_rps, 1)}
        con, con_rps = concurrent(url, recs, a.concurrency)
        out["http_concurrent"] = {**pct(con), "throughput_rps": round(con_rps, 1), "threads": a.concurrency}
        out["batch_endpoint"] = []
        with httpx.Client(timeout=60) as c:
            for bs in (1, 10, 100, 1000):
                lat = [timed_post(c, url + "/predict/batch", {"records": recs[:bs]}) for _ in range(30)]
                p = pct(lat)
                out["batch_endpoint"].append({"batch_size": bs, "p50_ms": p["p50_ms"], "p95_ms": p["p95_ms"],
                                              "records_per_sec": round(bs / (p["p50_ms"] / 1000), 1)})
        out["robustness"] = robustness(url)

    with server({"CHURN_FORCE_FALLBACK": "1"}) as url:
        fb, fb_rps = sequential(url, recs[:1000])
        out["http_sequential_fallback"] = {**pct(fb), "throughput_rps": round(fb_rps, 1)}
        out["fallback_health"] = httpx.get(url + "/health").json()

    # 6. batch CLI throughput on 100k rows
    from serving.app import run_batch
    big = C.ROOT / "outputs" / "bench_100k.csv"
    big.parent.mkdir(exist_ok=True)
    _, _, te = load_splits()
    pd.concat([te] * (100_000 // len(te) + 1)).head(100_000).to_csv(big, index=False)
    out["batch_cli_100k"] = run_batch(str(big), str(C.ROOT / "outputs" / "bench_100k_scored.csv"))

    (C.REPORT_DIR / "benchmark.json").write_text(json.dumps(out, indent=2), newline="\n")
    np.savez(C.REPORT_DIR / "latency_samples.npz", seq=seq, con=con, inproc=inproc, fb=fb)
    print(json.dumps({k: v for k, v in out.items() if k != "robustness"}, indent=2))
    for r in out["robustness"]:
        print(f"{r['status']}  {r['case']:<38} {r['outcome'][:110]}")


if __name__ == "__main__":
    main()

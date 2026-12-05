"""Inference entrypoint: FastAPI online service AND batch scoring CLI.

Online:  uvicorn serving.app:app --host 0.0.0.0 --port 8000     (docs at /docs)
Batch:   python -m serving.app --input data/test.csv --output outputs/scored.csv

Both paths share one ModelService, so online and batch predictions are
identical (no training/serving skew). Batch CLI:
* Validates every row with the same Pydantic schema as the API;
  invalid rows go to a .rejects.csv next to the output (scored.csv -> scored.rejects.csv)
  with the reason, never silently dropped.
* Scores valid rows in vectorised chunks, writes customerID + score + decision.
* Logs throughput (records/sec) and exits non-zero if nothing could be scored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
import uuid
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import ValidationError

from src import data_pipeline as C
from src.data_pipeline import heuristic_score
from serving.schemas import (BatchRequest, BatchResponse, CustomerFeatures,
                             ErrorResponse, HealthResponse, Prediction)

# ======================================================================
# Model loading + scoring (shared by API and batch CLI)
# ======================================================================
svc_log = logging.getLogger("model_service")
warnings.filterwarnings("ignore", message="X does not have valid feature names")


class ModelService:
    """Loads artifacts once; scores DataFrames; falls back to a rule on failure."""

    def __init__(self, artifact_dir: Path | str = C.ARTIFACT_DIR):
        self.artifact_dir = Path(artifact_dir)
        self.model = None
        self.meta: dict = {"model_version": "unloaded", "threshold": 0.5}
        self.load_error: str | None = None
        self.fallback_count = 0
        self.force_fallback = os.getenv("CHURN_FORCE_FALLBACK", "0") == "1"
        self._load()

    # ---------------------------------------------------------------- loading
    def _load(self):
        try:
            meta = json.loads((self.artifact_dir / "metadata.json").read_text())
            path = self.artifact_dir / "model.joblib"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != meta["model_sha256"]:
                raise RuntimeError("model.joblib checksum does not match metadata.json")
            self.model = joblib.load(path)
            self.meta = meta
            svc_log.info("Loaded %s (threshold=%.2f)", meta["model_version"], meta["threshold"])
        except Exception as exc:  # serve degraded rather than crash
            self.load_error = f"{type(exc).__name__}: {exc}"
            svc_log.error("Model load failed, serving heuristic fallback: %s", self.load_error)

    @property
    def ready(self) -> bool:
        return self.model is not None and not self.force_fallback

    @property
    def threshold(self) -> float:
        return float(self.meta["threshold"])

    @property
    def version(self) -> str:
        return self.meta["model_version"]

    # ---------------------------------------------------------------- scoring
    def input_warnings(self, X: pd.DataFrame) -> list[list[str]]:
        """Per-row data-quality flags (vectorised: one pass per column, not per row)."""
        known = self.meta.get("known_categories", {})
        rng = self.meta.get("numeric_train_range", {})
        out: list[list[str]] = [[] for _ in range(len(X))]

        def flag(mask, make):
            for i in np.flatnonzero(np.asarray(mask)):
                out[i].append(make(i))

        for f in C.NUMERIC_FEATURES:
            v = pd.to_numeric(X[f], errors="coerce").to_numpy(dtype=float)
            flag(np.isnan(v), lambda i, f=f: f"missing:{f}:imputed_with_train_median")
            if f in rng:
                lo, hi = rng[f]
                flag(~np.isnan(v) & ((v < lo) | (v > hi)),
                     lambda i, f=f, v=v: f"out_of_training_range:{f}={v[i]}")
        for f, cats in known.items():
            col = X[f].astype(str).to_numpy()
            flag(~np.isin(col, cats), lambda i, f=f, col=col: f"unseen_category:{f}={col[i]}")
        return out

    def score(self, X: pd.DataFrame) -> tuple[np.ndarray, str]:
        """Return (probabilities, scorer_name). Never raises for valid frames."""
        X = X[C.FEATURES].copy()
        # None -> NaN and object -> float, so imputers always see numeric dtypes
        for f in C.NUMERIC_FEATURES + C.BINARY_NUMERIC:
            X[f] = pd.to_numeric(X[f], errors="coerce").astype(float)
        if self.ready:
            try:
                p = self.model.predict_proba(X)[:, 1]
                if not np.all(np.isfinite(p)):
                    raise ValueError("non-finite model output")
                return p, "model"
            except Exception as exc:
                svc_log.exception("Model scoring failed, using fallback: %s", exc)
        self.fallback_count += len(X)
        return heuristic_score(X), "fallback_heuristic"

    def threshold_for(self, scorer: str) -> float:
        # the heuristic has its own cut-off, also chosen on validation at train time
        return self.threshold if scorer == "model" else float(self.meta.get("fallback_threshold", 0.31))


# ======================================================================
# Online path: FastAPI service
# ======================================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")
STATE = {"service": None, "start": time.time(), "requests": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["service"] = ModelService()   # load artifacts ONCE at startup
    STATE["start"] = time.time()
    yield


app = FastAPI(title="Telco Churn Scoring API", version=C.MODEL_VERSION, lifespan=lifespan,
              responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["x-request-id"] = rid
    response.headers["x-latency-ms"] = f"{ms:.2f}"
    log.info("rid=%s %s %s status=%s latency_ms=%.2f", rid, request.method,
             request.url.path, response.status_code, ms)
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    def field(loc):
        path = ".".join(str(x) for x in loc[1:])
        return path if path and not path.isdigit() else "body"
    details = [{"field": field(e["loc"]), "msg": e["msg"],
                "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content=ErrorResponse(
        error_code="INVALID_PAYLOAD", message="Request failed schema validation",
        details=details).model_dump())


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    # 404 / 405 etc. use the same error body as 422 and 503
    code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
    return JSONResponse(status_code=exc.status_code, headers=getattr(exc, "headers", None),
                        content=ErrorResponse(error_code=code, message=str(exc.detail)).model_dump())


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse(status_code=503, content=ErrorResponse(
        error_code="SCORING_UNAVAILABLE", message=type(exc).__name__).model_dump())


def _predict(records: list[CustomerFeatures]) -> list[Prediction]:
    svc: ModelService = STATE["service"]
    X = pd.DataFrame([r.model_dump() for r in records])
    proba, scorer = svc.score(X)
    thr = svc.threshold_for(scorer)
    warns = svc.input_warnings(X)
    STATE["requests"] += 1
    return [Prediction(customerID=r.customerID, churn_probability=round(float(p), 6),
                       churn_prediction=bool(p >= thr), threshold=thr, scorer=scorer,
                       model_version=svc.version, warnings=w)
            for r, p, w in zip(records, proba, warns)]


@app.get("/health", response_model=HealthResponse)
def health():
    svc: ModelService = STATE["service"]
    return HealthResponse(status="ok" if svc.ready else "degraded", model_loaded=svc.model is not None,
                          model_version=svc.version, uptime_s=round(time.time() - STATE["start"], 1),
                          requests_served=STATE["requests"], fallback_count=svc.fallback_count)


@app.get("/model-info")
def model_info():
    m = STATE["service"].meta
    return {k: m.get(k) for k in ("model_version", "model_sha256", "trained_at_utc", "threshold",
                                  "features", "cost_model", "library_versions")}


@app.post("/predict", response_model=Prediction)
def predict(record: CustomerFeatures):
    return _predict([record])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    t0 = time.perf_counter()
    preds = _predict(req.records)
    return BatchResponse(predictions=preds, n=len(preds),
                         latency_ms=round((time.perf_counter() - t0) * 1000, 2))


# ======================================================================
# Batch path: CLI scoring
# ======================================================================
batch_log = logging.getLogger("batch")
COLS = [C.ID_COL] + C.FEATURES


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ("tenure", "MonthlyCharges", "TotalCharges"):
        df[c] = pd.to_numeric(df[c].astype(str).str.strip().replace({"": None, "nan": None}), errors="coerce")
    return df


def validate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok, bad = [], []
    for rec in df[COLS].to_dict("records"):
        rec = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
        t = rec.get("tenure")
        if isinstance(t, float) and t.is_integer():
            rec["tenure"] = int(t)          # 12.0 from CSV -> 12; 1.5 stays and is rejected
        try:
            ok.append(CustomerFeatures(**rec).model_dump())
        except ValidationError as e:
            bad.append({C.ID_COL: rec.get(C.ID_COL),
                        "reason": "; ".join(f"{'.'.join(map(str, x['loc'])) or 'record'}: {x['msg']}" for x in e.errors())})
    return pd.DataFrame(ok, columns=COLS), pd.DataFrame(bad, columns=[C.ID_COL, "reason"])


def run_batch(input_path: str, output_path: str, chunksize: int = 50_000) -> dict:
    t_start = time.perf_counter()
    batch_log.info("batch start input=%s output=%s", input_path, output_path)
    svc = ModelService()
    out = Path(output_path)
    rej_path = out.with_suffix(".rejects.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    for stale in (out, rej_path):          # never leave results of an earlier run behind
        stale.unlink(missing_ok=True)
    n_in = n_ok = n_bad = 0
    t_score = 0.0
    first = True
    rejects = []
    try:
        chunks = pd.read_csv(input_path, chunksize=chunksize)
    except (FileNotFoundError, pd.errors.EmptyDataError) as exc:
        batch_log.error("cannot read input %s: %s", input_path, exc)
        sys.exit(2)
    for i, chunk in enumerate(chunks):
        missing = set(COLS) - set(chunk.columns)
        if missing:
            batch_log.error("input missing required columns: %s", sorted(missing))
            sys.exit(2)
        n_in += len(chunk)
        valid, bad = validate_rows(_coerce(chunk))
        rejects.append(bad)
        n_bad += len(bad)
        if valid.empty:
            batch_log.info("chunk %d: %d rows, 0 scored, %d rejected", i + 1, len(chunk), len(bad))
            continue
        t0 = time.perf_counter()
        proba, scorer = svc.score(valid)
        t_score += time.perf_counter() - t0
        thr = svc.threshold_for(scorer)
        warns = ["|".join(w) for w in svc.input_warnings(valid)]   # same flags as the API
        res = pd.DataFrame({C.ID_COL: valid[C.ID_COL], "churn_probability": np.round(proba, 6),
                            "churn_prediction": (proba >= thr).astype(int), "threshold": thr,
                            "scorer": scorer, "model_version": svc.version, "warnings": warns})
        res.to_csv(out, mode="w" if first else "a", header=first, index=False)
        first = False
        n_ok += len(valid)
        batch_log.info("chunk %d: %d rows, %d scored, %d rejected", i + 1, len(chunk), len(valid), len(bad))
    rej = pd.concat(rejects) if rejects else pd.DataFrame()
    if len(rej):
        rej.to_csv(rej_path, index=False)
    total = time.perf_counter() - t_start
    summary = {"input_rows": n_in, "scored": n_ok, "rejected": n_bad,
               "model_version": svc.version, "wall_seconds": round(total, 3),
               "scoring_seconds": round(t_score, 4),
               "end_to_end_records_per_sec": round(n_in / total, 1) if total else None,
               "model_only_records_per_sec": round(n_ok / t_score, 1) if t_score else None}
    batch_log.info("batch summary %s", json.dumps(summary))
    if n_ok == 0:
        sys.exit(2)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Batch scoring CLI: validate, score, write CSV with record IDs.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunksize", type=int, default=50_000)
    a = ap.parse_args()
    run_batch(a.input, a.output, a.chunksize)


if __name__ == "__main__":
    main()

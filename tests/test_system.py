"""Unit + integration tests: schemas, inference integrity, leakage, API, fallback.

Run: python -m pytest -q
"""
import json
import warnings

import numpy as np
import pandas as pd
import pytest

# third-party deprecation notice emitted by starlette's TestClient; not about this code
warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
from fastapi.testclient import TestClient  # noqa: E402

from src import data_pipeline as C
from src.data_pipeline import load_splits
from serving.app import ModelService
from serving.schemas import CustomerFeatures

GOOD = CustomerFeatures.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    from serving.app import app
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------- leakage
def test_splits_disjoint_and_stratified():
    tr, va, te = load_splits()
    ids = [set(x[C.ID_COL]) for x in (tr, va, te)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    rates = [x[C.TARGET].mean() for x in (tr, va, te)]
    assert max(rates) - min(rates) < 0.01


def test_preprocessor_fitted_on_train_only():
    """Imputer medians inside the saved pipeline must equal TRAIN medians."""
    import joblib
    tr, _, _ = load_splits()
    model = joblib.load(C.ARTIFACT_DIR / "model.joblib")
    imp = model.named_steps["pre"].named_steps["columns"].named_transformers_["num"].named_steps["impute"]
    assert np.isclose(imp.statistics_[0], tr["tenure"].median())
    assert np.isclose(imp.statistics_[2], tr["TotalCharges"].median())


def test_target_and_id_not_features():
    assert C.TARGET not in C.FEATURES and C.ID_COL not in C.FEATURES


# ---------------------------------------------------------------- schema
def test_schema_accepts_valid():
    assert CustomerFeatures(**GOOD).tenure == 1


@pytest.mark.parametrize("patch", [
    {"tenure": -3}, {"MonthlyCharges": "abc"}, {"SeniorCitizen": 2},
    {"unknown_field": 1}, {"Contract": ""}, {"TotalCharges": 1e9},
    {"tenure": 2, "MonthlyCharges": 20, "TotalCharges": 50_000},
])
def test_schema_rejects_malformed(patch):
    with pytest.raises(Exception):
        CustomerFeatures(**{**GOOD, **patch})


# ---------------------------------------------------------------- inference integrity
def test_batch_equals_single_and_deterministic():
    svc = ModelService()
    _, _, te = load_splits()
    X = te[C.FEATURES].head(50)
    p_batch, s = svc.score(X)
    p_single = np.array([svc.score(X.iloc[[i]])[0][0] for i in range(len(X))])
    assert s == "model"
    assert np.allclose(p_batch, p_single)
    assert np.allclose(p_batch, svc.score(X)[0])
    assert ((p_batch >= 0) & (p_batch <= 1)).all()


def test_metrics_beat_baseline():
    m = json.loads((C.REPORT_DIR / "metrics.json").read_text())["results"]
    assert m["LightGBM (tuned)"]["test"]["pr_auc"] > m["Dummy (prior)"]["test"]["pr_auc"] + 0.2
    assert m["LightGBM (tuned)"]["test"]["pr_auc"] > m["Heuristic rule"]["test"]["pr_auc"]


# ---------------------------------------------------------------- API
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok(client):
    r = client.post("/predict", json=GOOD)
    body = r.json()
    assert r.status_code == 200
    assert body["scorer"] == "model" and 0 <= body["churn_probability"] <= 1
    assert body["warnings"] == []


def test_predict_missing_and_unseen_are_flagged(client):
    r = client.post("/predict", json={**GOOD, "TotalCharges": None, "PaymentMethod": "Crypto wallet"})
    assert r.status_code == 200
    w = r.json()["warnings"]
    assert any(x.startswith("missing:TotalCharges") for x in w)
    assert any(x.startswith("unseen_category:PaymentMethod") for x in w)


def test_predict_malformed_returns_structured_422(client):
    r = client.post("/predict", json={**GOOD, "tenure": "ten"})
    assert r.status_code == 422
    assert r.json()["error_code"] == "INVALID_PAYLOAD"
    assert r.json()["details"][0]["field"] == "tenure"


def test_batch_endpoint(client):
    r = client.post("/predict/batch", json={"records": [GOOD] * 5})
    assert r.status_code == 200 and r.json()["n"] == 5


def test_fallback_when_model_unavailable(tmp_path):
    svc = ModelService(artifact_dir=tmp_path)    # empty dir -> load fails
    assert not svc.ready
    X = pd.DataFrame([GOOD])
    p, scorer = svc.score(X)
    assert scorer == "fallback_heuristic" and 0 <= p[0] <= 1


# ---------------------------------------------------------------- edge cases
def test_numeric_customer_id_and_all_numerics_missing(client):
    r = client.post("/predict", json={**GOOD, "customerID": 98765, "tenure": None,
                                      "MonthlyCharges": None, "TotalCharges": None})
    assert r.status_code == 200
    body = r.json()
    assert body["customerID"] == "98765"
    assert sum(w.startswith("missing:") for w in body["warnings"]) == 3


def test_batch_endpoint_limits(client):
    assert client.post("/predict/batch", json={"records": []}).status_code == 422
    assert client.post("/predict/batch", json={"records": [GOOD] * 1001}).status_code == 422


def test_unhandled_error_returns_structured_503(monkeypatch):
    from serving import app as app_module
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        def boom(*a, **k):
            raise RuntimeError("simulated outage")
        monkeypatch.setattr(app_module.STATE["service"], "score", boom)
        r = c.post("/predict", json=GOOD)
    assert r.status_code == 503 and r.json()["error_code"] == "SCORING_UNAVAILABLE"


def test_batch_cli_messy_file(tmp_path):
    from serving.app import run_batch
    df = load_splits()[2].head(6).astype(object)
    df.loc[0, "customerID"] = 12345          # numeric id -> kept
    df.loc[1, "tenure"] = 1.5                # fractional -> rejected
    df.loc[2, "PaymentMethod"] = "Crypto"    # unseen -> scored + warning
    df.loc[3, "MonthlyCharges"] = -1         # invalid -> rejected
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    df.to_csv(src, index=False)
    summary = run_batch(str(src), str(out))
    assert summary["scored"] == 4 and summary["rejected"] == 2
    scored = pd.read_csv(out)
    assert "12345" in scored["customerID"].astype(str).tolist()
    assert scored["warnings"].fillna("").str.contains("unseen_category:PaymentMethod").any()
    assert len(pd.read_csv(out.with_suffix(".rejects.csv"))) == 2


def test_batch_cli_bad_input_and_no_stale_files(tmp_path):
    from serving.app import run_batch
    out = tmp_path / "out.csv"
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(SystemExit) as e:
        run_batch(str(empty), str(out))
    assert e.value.code == 2
    # a clean run must remove a rejects file left over from an earlier run
    out.with_suffix(".rejects.csv").write_text("customerID,reason\nold,stale\n")
    good = tmp_path / "good.csv"
    load_splits()[2].head(3).to_csv(good, index=False)
    assert run_batch(str(good), str(out))["rejected"] == 0
    assert not out.with_suffix(".rejects.csv").exists() and len(pd.read_csv(out)) == 3


def test_unknown_route_uses_uniform_error_body(client):
    r = client.get("/no-such-endpoint")
    assert r.status_code == 404 and r.json()["error_code"] == "NOT_FOUND"
    assert client.get("/predict").json()["error_code"] == "METHOD_NOT_ALLOWED"

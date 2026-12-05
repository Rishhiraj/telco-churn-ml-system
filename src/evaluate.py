"""Metrics (PR-AUC, recall@precision, F1-macro, business cost, CIs), confusion
matrix and PR curve of the saved model, and PSI/KS drift monitoring.

Run:  python -m src.evaluate     (re-scores the saved artifact, then runs the drift demo)
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from src import data_pipeline as C


def expected_cost(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tp * C.COST_TP + fp * C.COST_FP + fn * C.COST_FN + tn * C.COST_TN)


def do_nothing_cost(y_true) -> float:
    return float(np.sum(y_true) * C.COST_FN)


def best_cost_threshold(y_true, proba) -> tuple[float, float]:
    """Threshold minimising expected business cost (search on VALIDATION only)."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [expected_cost(y_true, (proba >= t).astype(int)) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def recall_at_precision(y_true, proba, min_precision=0.60) -> float:
    p, r, _ = precision_recall_curve(y_true, proba)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def full_report(y_true, proba, threshold) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost = expected_cost(y_true, y_pred)
    base = do_nothing_cost(y_true)
    return {
        "threshold": round(float(threshold), 3),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "recall_at_p60": round(recall_at_precision(y_true, proba, 0.60), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1_churn": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "accuracy": round(float((y_pred == y_true).mean()), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "expected_cost_usd": round(cost, 0),
        "do_nothing_cost_usd": round(base, 0),
        "savings_vs_do_nothing_usd": round(base - cost, 0),
        "cost_per_customer_usd": round(cost / len(y_true), 2),
    }


def bootstrap_ci(y_true, proba, fn=average_precision_score, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        stats.append(fn(y_true[idx], proba[idx]))
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


# ======================================================================
# Drift monitoring
# Data / prediction drift: PSI for every feature + KS test for numerics.
#
# build_reference() is called once at training time and stored in
# artifacts/drift_reference.json; compare() runs on any scoring window.
#
# Thresholds (industry convention):
#   PSI < 0.10 stable | 0.10-0.25 moderate (warn) | > 0.25 major (alert)
#   KS  p-value < 0.01 with statistic > 0.10 -> numeric distribution shift
# ======================================================================
EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25


def _psi(ref_p: np.ndarray, cur_p: np.ndarray) -> float:
    ref_p = np.clip(ref_p, EPS, None)
    cur_p = np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def build_reference(X: pd.DataFrame, scores: np.ndarray, bins: int = 10) -> dict:
    ref = {"numeric": {}, "categorical": {}}
    for f in C.NUMERIC_FEATURES:
        v = pd.to_numeric(X[f], errors="coerce").dropna().to_numpy()
        edges = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(v, edges)
        ref["numeric"][f] = {"edges": [float(e) if np.isfinite(e) else None for e in edges],
                             "props": (counts / counts.sum()).tolist(),
                             "sample": np.random.default_rng(0).choice(v, min(2000, len(v)), replace=False).tolist()}
    for f in C.CATEGORICAL_FEATURES + C.BINARY_NUMERIC:
        p = X[f].astype(str).value_counts(normalize=True)
        ref["categorical"][f] = p.to_dict()
    edges = np.linspace(0, 1, bins + 1)
    counts, _ = np.histogram(scores, edges)
    ref["score"] = {"edges": edges.tolist(), "props": (counts / counts.sum()).tolist(),
                    "mean": float(np.mean(scores))}
    return ref


def _edges(raw):
    return np.array([(-np.inf if i == 0 else np.inf) if e is None else e for i, e in enumerate(raw)])


def compare(ref: dict, X: pd.DataFrame, scores: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for f, r in ref["numeric"].items():
        v = pd.to_numeric(X[f], errors="coerce").dropna().to_numpy()
        counts, _ = np.histogram(v, _edges(r["edges"]))
        psi = _psi(np.array(r["props"]), counts / max(counts.sum(), 1))
        ks = stats.ks_2samp(np.array(r["sample"]), v)
        rows.append({"feature": f, "type": "numeric", "psi": psi,
                     "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)})
    for f, props in ref["categorical"].items():
        cur = X[f].astype(str).value_counts(normalize=True)
        cats = sorted(set(props) | set(cur.index))
        psi = _psi(np.array([props.get(c, 0) for c in cats]), np.array([cur.get(c, 0) for c in cats]))
        rows.append({"feature": f, "type": "categorical", "psi": psi, "ks_stat": np.nan, "ks_p": np.nan})
    if scores is not None:
        counts, _ = np.histogram(scores, np.array(ref["score"]["edges"]))
        rows.append({"feature": "model_score", "type": "prediction",
                     "psi": _psi(np.array(ref["score"]["props"]), counts / counts.sum()),
                     "ks_stat": np.nan, "ks_p": np.nan})
    df = pd.DataFrame(rows)
    df["status"] = np.where(df.psi > PSI_ALERT, "ALERT", np.where(df.psi > PSI_WARN, "WARN", "ok"))
    ks_flag = (df.ks_p < 0.01) & (df.ks_stat > 0.10)
    df.loc[ks_flag & (df.status == "ok"), "status"] = "WARN"
    return df.sort_values("psi", ascending=False).reset_index(drop=True)


def drift_report():
    """Drift-monitoring demo: compares scoring windows against the training reference.

    Scenarios
      A. test set as-is                       (expected: no drift)
      B. price rise: MonthlyCharges +20%      (data drift on a numeric feature)
      C. acquisition campaign: 60% of the window are new month-to-month
         customers with tenure <= 6, paying by electronic check  (covariate drift)
      D. concept drift: features unchanged, but 25% of one-year-contract
         non-churners relabelled as churners (their churn rate ~13% -> ~35%);
         only visible once labels arrive -> PR-AUC drop
    Writes artifacts/drift_report.json
    """
    from src.data_pipeline import load_splits

    ref = json.loads((C.ARTIFACT_DIR / "drift_reference.json").read_text())
    model = joblib.load(C.ARTIFACT_DIR / "model.joblib")
    thr = json.loads((C.ARTIFACT_DIR / "metadata.json").read_text())["threshold"]
    _, _, te = load_splits()
    rng = np.random.default_rng(7)

    scen = {"A_no_drift": te.copy()}
    b = te.copy()
    b["MonthlyCharges"] *= 1.20
    b["TotalCharges"] *= 1.20
    scen["B_price_rise_20pct"] = b
    c = te.copy()
    idx = rng.choice(len(c), int(0.6 * len(c)), replace=False)
    c.loc[idx, "Contract"] = "Month-to-month"
    c.loc[idx, "tenure"] = rng.integers(0, 7, len(idx))
    c.loc[idx, "PaymentMethod"] = "Electronic check"
    c.loc[idx, "TotalCharges"] = c.loc[idx, "tenure"].clip(lower=1) * c.loc[idx, "MonthlyCharges"]
    scen["C_acquisition_campaign"] = c

    report = {}
    for name, df in scen.items():
        p = model.predict_proba(df[C.FEATURES])[:, 1]
        t = compare(ref, df[C.FEATURES], p)
        report[name] = {
            "n_alert": int((t.status == "ALERT").sum()), "n_warn": int((t.status == "WARN").sum()),
            "mean_score": round(float(p.mean()), 4), "ref_mean_score": round(ref["score"]["mean"], 4),
            "flag_rate": round(float((p >= thr).mean()), 4),
            "top": t.head(6).round(4).replace({np.nan: None}).to_dict("records"),
        }
        print(f"\n== {name}: alerts={report[name]['n_alert']} warns={report[name]['n_warn']} "
              f"mean_score={p.mean():.3f} (ref {ref['score']['mean']:.3f})")
        print(t.head(6).round(4).to_string(index=False))

    # D. concept drift: same X, relationship y|X changes
    d = te.copy()
    one_yr = (d["Contract"] == "One year") & (d[C.TARGET] == 0)
    flip = d[one_yr].sample(frac=0.25, random_state=1).index
    d.loc[flip, C.TARGET] = 1
    p = model.predict_proba(d[C.FEATURES])[:, 1]
    feat_psi = compare(ref, d[C.FEATURES], p)
    report["D_concept_drift"] = {
        "max_feature_psi": round(float(feat_psi.psi.max()), 4),
        "pr_auc_before": round(float(average_precision_score(te[C.TARGET], model.predict_proba(te[C.FEATURES])[:, 1])), 4),
        "pr_auc_after": round(float(average_precision_score(d[C.TARGET], p)), 4),
        "label_rate_before": round(float(te[C.TARGET].mean()), 4),
        "label_rate_after": round(float(d[C.TARGET].mean()), 4),
    }
    print("\n== D_concept_drift", report["D_concept_drift"])
    (C.REPORT_DIR / "drift_report.json").write_text(json.dumps(report, indent=2), newline="\n")


def main():
    """Independent re-evaluation of the SERIALISED artifact on the test set:
    metrics, confusion matrix and PR curve.

    Proves the exported model.joblib + metadata.json reproduce the metrics in
    artifacts/metrics.json (no reliance on in-memory training objects).
    """
    from src.data_pipeline import load_splits

    _, _, test = load_splits()
    model = joblib.load(C.ARTIFACT_DIR / "model.joblib")
    meta = json.loads((C.ARTIFACT_DIR / "metadata.json").read_text())
    proba = model.predict_proba(test[C.FEATURES])[:, 1]
    y = test[C.TARGET].values
    rep = full_report(y, proba, meta["threshold"])
    cm = rep["confusion"]
    print(f"Test set: {len(y)} customers, {int(y.sum())} churners | threshold {meta['threshold']}")
    print("                 predicted stay  predicted churn")
    print(f"actual stay      {cm['tn']:>14}  {cm['fp']:>15}")
    print(f"actual churn     {cm['fn']:>14}  {cm['tp']:>15}")
    for k in ("pr_auc", "roc_auc", "recall_at_p60", "precision", "recall", "f1_macro", "brier",
              "expected_cost_usd", "savings_vs_do_nothing_usd"):
        print(f"{k:28s}{rep[k]}")
    saved = json.loads((C.REPORT_DIR / "metrics.json").read_text())["results"]["LightGBM (tuned)"]["test"]
    same = all(saved[k] == rep[k] for k in ("pr_auc", "roc_auc", "f1_macro", "expected_cost_usd"))
    print("matches artifacts/metrics.json:", same)
    (C.REPORT_DIR / "test_evaluation.json").write_text(json.dumps(rep, indent=2), newline="\n")

    # PR curve of the saved artifact (points as CSV + a plot)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prec, rec, thr = precision_recall_curve(y, proba)
    pd.DataFrame({"threshold": np.append(thr, np.nan), "precision": prec, "recall": rec}).to_csv(
        C.REPORT_DIR / "pr_curve_test.csv", index=False, lineterminator="\n")
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot(rec, prec, color="#257de0", lw=2, label=f"LightGBM (PR-AUC {rep['pr_auc']:.3f})")
    ax.axhline(y.mean(), color="#666666", lw=1, ls="--", label=f"no-skill = prevalence {y.mean():.3f}")
    i = int(np.argmin(np.abs(thr - meta["threshold"])))
    ax.plot(rec[i], prec[i], "o", ms=7, color="#257de0", mec="white", mew=2)
    ax.annotate(f"operating point t={meta['threshold']}", (rec[i], prec[i]), xytext=(6, 8),
                textcoords="offset points", fontsize=8)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02); ax.set_xlim(0, 1)
    ax.set_title("Saved model - test-set PR curve", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(C.FIG_DIR / "pr_curve_eval.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote artifacts/test_evaluation.json, artifacts/pr_curve_test.csv, artifacts/pr_curve_eval.png")
    if not same:
        raise SystemExit(1)
    drift_report()


if __name__ == "__main__":
    main()

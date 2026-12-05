"""Train baselines + LightGBM, tune, pick a cost-optimal threshold, export.

Run:  python -m src.train
Protocol (no information from val/test reaches model fitting):
  * hyper-parameters  -> 5-fold stratified CV on TRAIN (PR-AUC)
  * decision threshold -> minimum business cost on VALIDATION
  * reported numbers   -> TEST, used only for final reporting (no decision is taken on it)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src import data_pipeline as C
from src.data_pipeline import build_preprocessor, heuristic_score, load_splits
from src.evaluate import best_cost_threshold, bootstrap_ci, build_reference, full_report

warnings.filterwarnings("ignore", category=UserWarning)
log = logging.getLogger("train")


def lgbm_pipeline(**params) -> Pipeline:
    clf = lgb.LGBMClassifier(objective="binary", random_state=C.SEED, n_jobs=1,
                             verbose=-1, **params)
    return Pipeline([("pre", build_preprocessor(scale=False)), ("clf", clf)])


def tune_lgbm(X, y):
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    grid = {
        "n_estimators": [200, 400],
        "learning_rate": [0.03],
        "num_leaves": [7, 15],
        "min_child_samples": [20, 50],
        "reg_lambda": [1.0, 5.0],
        "scale_pos_weight": [1.0, pos_weight],   # unweighted vs class-weighted loss
        "subsample": [0.8], "subsample_freq": [1], "colsample_bytree": [0.8],
    }
    keys = list(grid)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    results = []
    for combo in itertools.product(*grid.values()):
        params = dict(zip(keys, combo))
        s = cross_val_score(lgbm_pipeline(**params), X, y, cv=cv,
                            scoring="average_precision", n_jobs=1)
        results.append({**params, "cv_pr_auc": float(s.mean()), "cv_std": float(s.std())})
    results.sort(key=lambda r: r["cv_pr_auc"], reverse=True)
    return results, pos_weight


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    C.ARTIFACT_DIR.mkdir(exist_ok=True)
    train, val, test = load_splits()
    Xtr, ytr = train[C.FEATURES], train[C.TARGET].values
    Xva, yva = val[C.FEATURES], val[C.TARGET].values
    Xte, yte = test[C.FEATURES], test[C.TARGET].values

    models = {}
    # 1) Dummy prior: predicts base rate for everyone
    dummy = Pipeline([("pre", build_preprocessor()), ("clf", DummyClassifier(strategy="prior"))]).fit(Xtr, ytr)
    models["Dummy (prior)"] = lambda X: dummy.predict_proba(X)[:, 1]
    # 2) Hand-written rule (no fitting) - also the serving fallback
    models["Heuristic rule"] = heuristic_score
    # 3) Class-weighted logistic regression
    logreg = Pipeline([("pre", build_preprocessor()),
                       ("clf", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"))]).fit(Xtr, ytr)
    models["LogReg (balanced)"] = lambda X: logreg.predict_proba(X)[:, 1]

    # 4) LightGBM tuned by CV on train
    t0 = time.time()
    search, pos_weight = tune_lgbm(Xtr, ytr)
    tune_s = time.time() - t0
    best = {k: v for k, v in search[0].items() if k not in ("cv_pr_auc", "cv_std")}
    best_weighted = next(r for r in search if r["scale_pos_weight"] != 1.0)
    log.info("best CV PR-AUC %.4f params %s", search[0]["cv_pr_auc"], best)

    t0 = time.time()
    lgbm = lgbm_pipeline(**best).fit(Xtr, ytr)
    fit_s = time.time() - t0
    models["LightGBM (tuned)"] = lambda X: lgbm.predict_proba(X)[:, 1]
    # best class-weighted config (scale_pos_weight = n_neg/n_pos) for comparison
    w = {k: v for k, v in best_weighted.items() if k not in ("cv_pr_auc", "cv_std")}
    lgbm_w = lgbm_pipeline(**w).fit(Xtr, ytr)
    models["LightGBM (class-weighted)"] = lambda X: lgbm_w.predict_proba(X)[:, 1]

    # Thresholds chosen on VALIDATION, metrics reported on TEST
    results, curves = {}, {}
    for name, score in models.items():
        pva, pte = score(Xva), score(Xte)
        if name == "Dummy (prior)":
            thr = 0.5  # constant score; any threshold is degenerate
        else:
            thr, _ = best_cost_threshold(yva, pva)
        results[name] = {"val": full_report(yva, pva, thr), "test": full_report(yte, pte, thr)}
        curves[name] = pte
        log.info("%-22s test PR-AUC=%.4f cost=$%.0f thr=%.2f", name,
                 results[name]["test"]["pr_auc"], results[name]["test"]["expected_cost_usd"], thr)

    final_thr = results["LightGBM (tuned)"]["val"]["threshold"]
    p_final = curves["LightGBM (tuned)"]
    results["LightGBM (tuned)"]["test"]["pr_auc_95ci"] = bootstrap_ci(yte, p_final)
    results["LogReg (balanced)"]["test"]["pr_auc_95ci"] = bootstrap_ci(yte, curves["LogReg (balanced)"])
    # default 0.5 threshold, to show why tuning matters
    results["LightGBM (tuned)"]["test_at_0.5"] = full_report(yte, p_final, 0.5)

    # Feature importance (gain), aggregated back to raw feature names
    pre, clf = lgbm.named_steps["pre"], lgbm.named_steps["clf"]
    names = pre.named_steps["columns"].get_feature_names_out()
    gain = pd.Series(clf.booster_.feature_importance("gain"), index=names)
    agg = {}
    for n, g in gain.items():
        raw = next((f for f in C.CATEGORICAL_FEATURES if n.startswith(f + "_")), n)
        agg[raw] = agg.get(raw, 0) + g
    imp = (pd.Series(agg) / sum(agg.values())).sort_values(ascending=False).round(4)

    # ---- Export artifacts --------------------------------------------------
    model_path = C.ARTIFACT_DIR / "model.joblib"
    joblib.dump(lgbm, model_path)
    joblib.dump(logreg, C.ARTIFACT_DIR / "baseline_logreg.joblib")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    cats = {f: sorted(train[f].dropna().astype(str).unique().tolist()) for f in C.CATEGORICAL_FEATURES}
    metadata = {
        "model_version": C.MODEL_VERSION,
        "model_sha256": digest,
        "trained_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "threshold": final_thr,
        "fallback_threshold": results["Heuristic rule"]["val"]["threshold"],
        "features": C.FEATURES,
        "known_categories": cats,
        "numeric_train_range": {f: [float(train[f].min()), float(train[f].max())] for f in C.NUMERIC_FEATURES},
        "best_params": best,
        "pos_weight": round(pos_weight, 4),
        "cost_model": {"fp": C.COST_FP, "fn": C.COST_FN, "tp": C.COST_TP, "tn": C.COST_TN},
        "train_rows": int(len(train)), "train_churn_rate": round(float(ytr.mean()), 4),
        "library_versions": {"sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
    }
    (C.ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), newline="\n")
    ref = build_reference(train[C.FEATURES], lgbm.predict_proba(Xtr)[:, 1])
    (C.ARTIFACT_DIR / "drift_reference.json").write_text(json.dumps(ref, indent=2), newline="\n")

    C.REPORT_DIR.mkdir(exist_ok=True)
    (C.REPORT_DIR / "metrics.json").write_text(json.dumps({
        "results": results,
        "cv_search_top5": search[:5],
        "cv_best_weighted": best_weighted,
        "n_configs": len(search),
        "tune_seconds": round(tune_s, 1), "fit_seconds": round(fit_s, 2),
        "feature_importance_gain": imp.to_dict(),
    }, indent=2), newline="\n")
    np.savez(C.REPORT_DIR / "test_scores.npz", y=yte, **{k.replace(" ", "_"): v for k, v in curves.items()})
    log.info("Artifacts written to %s (threshold=%.2f)", C.ARTIFACT_DIR, final_thr)


if __name__ == "__main__":
    main()

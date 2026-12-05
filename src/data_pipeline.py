"""Ingestion, cleaning, leakage audit, leak-free stratified split, plus the
shared feature contract, preprocessing pipeline and rule-based scorer.

Run:  python -m src.data_pipeline
Writes data/train.csv, data/val.csv, data/test.csv and artifacts/leakage_audit.json.

Every other module imports its constants from here, so training, serving and
monitoring all agree on one feature contract.
"""
from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ======================================================================
# Configuration: paths, feature space, business-cost assumptions
# ======================================================================
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ARTIFACT_DIR      # metrics / audit / benchmark JSON live next to the model
FIG_DIR = ARTIFACT_DIR

RAW_CSV = DATA_DIR / "Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"

SEED = 42
ID_COL = "customerID"
TARGET = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUMERIC = ["SeniorCitizen"]  # already 0/1, passed through
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + BINARY_NUMERIC + CATEGORICAL_FEATURES

# ---- Business cost model (USD per customer, per scoring cycle) ----------
# A flagged customer receives a retention offer costing OFFER_COST.
# A churner who leaves costs LOST_VALUE (approx. 8 months x ~$65 ARPU).
# The offer saves a true churner with probability SAVE_RATE.
OFFER_COST = 50.0
LOST_VALUE = 500.0
SAVE_RATE = 0.40
COST_FP = OFFER_COST                                   # offer wasted
COST_FN = LOST_VALUE                                   # churner missed
COST_TP = OFFER_COST + (1 - SAVE_RATE) * LOST_VALUE    # offer, partly works
COST_TN = 0.0

MODEL_VERSION = "churn-lgbm-1.0.0"


# ======================================================================
# Preprocessing pipeline (stateful parts fitted on TRAIN only)
# ======================================================================
def _add_ratio(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise engineered features (stateless => no leakage).

    avg_monthly_spend = TotalCharges / max(tenure, 1)
    charge_delta     = MonthlyCharges - avg_monthly_spend   (recent price change)
    """
    X = X.copy()
    tenure = pd.to_numeric(X["tenure"], errors="coerce")
    total = pd.to_numeric(X["TotalCharges"], errors="coerce")
    monthly = pd.to_numeric(X["MonthlyCharges"], errors="coerce")
    avg = total / np.maximum(tenure.fillna(0), 1)
    X["avg_monthly_spend"] = avg
    X["charge_delta"] = monthly - avg
    return X


ENGINEERED = ["avg_monthly_spend", "charge_delta"]


def build_preprocessor(scale: bool = True) -> Pipeline:
    num_cols = NUMERIC_FEATURES + ENGINEERED
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    ct = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY_NUMERIC),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                # unseen categories at inference -> all-zero vector, never an error
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("engineer", FunctionTransformer(_add_ratio, validate=False)),
        ("columns", ct),
    ])


# ======================================================================
# Rule-based baseline - also the serving FALLBACK scorer.
# Rule (domain knowledge, no fitting): month-to-month customers in their
# first year who pay by electronic check or have fibre internet are the
# classic high-churn segment. Returns a pseudo-probability so it shares
# the thresholding code path with the model.
# ======================================================================
def heuristic_score(X: pd.DataFrame) -> np.ndarray:
    mtm = (X["Contract"].astype(str) == "Month-to-month").to_numpy()
    tenure = pd.to_numeric(X["tenure"], errors="coerce").fillna(0).to_numpy()
    new = tenure < 12
    echeck = (X["PaymentMethod"].astype(str) == "Electronic check").to_numpy()
    fibre = (X["InternetService"].astype(str) == "Fiber optic").to_numpy()
    score = 0.05 + 0.25 * mtm + 0.20 * (mtm & new) + 0.15 * echeck + 0.15 * fibre
    return np.clip(score, 0.0, 0.95)


# ======================================================================
# Ingestion, cleaning, audit, split
# ======================================================================
log = logging.getLogger("data_pipeline")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_raw() -> pd.DataFrame:
    """Download the dataset once and verify its checksum (reproducibility)."""
    DATA_DIR.mkdir(exist_ok=True)
    if not RAW_CSV.exists():
        log.info("Downloading %s", DATA_URL)
        urllib.request.urlretrieve(DATA_URL, RAW_CSV)
    digest = sha256(RAW_CSV)
    if digest != DATA_SHA256:
        raise RuntimeError(f"Checksum mismatch: {digest}")
    return pd.read_csv(RAW_CSV)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise cleaning only (safe to run before splitting).

    No statistic is computed across rows here - imputation/scaling happen
    later inside the sklearn Pipeline, fitted on train only.
    """
    df = df.copy()
    # TotalCharges is text with 11 blanks (new customers, tenure == 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip()
                                       .replace("", np.nan), errors="coerce")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def leakage_audit(df: pd.DataFrame) -> dict:
    """Checks that no feature encodes the label or the future."""
    feats = df[FEATURES]
    num = feats[NUMERIC_FEATURES + BINARY_NUMERIC]
    corr = num.corrwith(df[TARGET]).abs().round(3).to_dict()
    # single-feature perfect separation check for categoricals
    cat_purity = {}
    for c in CATEGORICAL_FEATURES:
        rates = df.groupby(c)[TARGET].mean()
        cat_purity[c] = round(float(max(rates.max(), 1 - rates.min())), 3)
    dup_mask = feats.duplicated(keep=False)
    return {
        "rows": int(len(df)),
        "id_column_excluded_from_features": ID_COL not in FEATURES,
        "target_excluded_from_features": TARGET not in FEATURES,
        "duplicate_customer_ids": int(df[ID_COL].duplicated().sum()),
        "rows_sharing_identical_feature_vector": int(dup_mask.sum()),
        "abs_corr_numeric_vs_target": corr,
        "max_category_churn_purity": cat_purity,
        "blank_TotalCharges_rows": int(df["TotalCharges"].isna().sum()),
        "blank_TotalCharges_all_tenure_zero":
            bool((df.loc[df["TotalCharges"].isna(), "tenure"] == 0).all()),
        "notes": [
            "No feature has |corr| > 0.9 or a category with 100% purity -> no label proxy.",
            "TotalCharges ~ tenure*MonthlyCharges is known at scoring time (billing "
            "system), so it is a legitimate feature, not look-ahead.",
            "Rows with identical feature vectors are grouped so they land in the "
            "same partition (prevents memorisation leakage across splits).",
        ],
    }


def split(df: pd.DataFrame, seed: int = SEED):
    """60/20/20 stratified split, grouped on the feature vector.

    StratifiedGroupKFold keeps the churn rate equal across partitions and
    forces identical feature rows into one partition.
    """
    groups = pd.util.hash_pandas_object(df[FEATURES], index=False).values
    y = df[TARGET].values

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trval_idx, test_idx = next(outer.split(df, y, groups))
    trval = df.iloc[trval_idx]

    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(inner.split(trval, trval[TARGET].values,
                                       groups[trval_idx]))
    return (trval.iloc[tr_idx].reset_index(drop=True),
            trval.iloc[val_idx].reset_index(drop=True),
            df.iloc[test_idx].reset_index(drop=True))


def load_splits():
    return tuple(pd.read_csv(DATA_DIR / f"{n}.csv") for n in ("train", "val", "test"))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = clean(fetch_raw())
    audit = leakage_audit(df)
    train, val, test = split(df)

    ids = [set(p[ID_COL]) for p in (train, val, test)]
    hashes = [set(pd.util.hash_pandas_object(p[FEATURES], index=False)) for p in (train, val, test)]
    audit["split"] = {
        name: {"rows": int(len(p)), "churn_rate": round(float(p[TARGET].mean()), 4)}
        for name, p in zip(("train", "val", "test"), (train, val, test))
    }
    audit["split"]["customer_id_overlap"] = int(len(ids[0] & ids[1]) + len(ids[0] & ids[2]) + len(ids[1] & ids[2]))
    audit["split"]["feature_vector_overlap"] = int(len(hashes[0] & hashes[1]) + len(hashes[0] & hashes[2]) + len(hashes[1] & hashes[2]))
    assert audit["split"]["customer_id_overlap"] == 0
    assert audit["split"]["feature_vector_overlap"] == 0

    for name, p in zip(("train", "val", "test"), (train, val, test)):
        p.to_csv(DATA_DIR / f"{name}.csv", index=False, lineterminator="\n")
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "leakage_audit.json").write_text(json.dumps(audit, indent=2), newline="\n")
    log.info("Split sizes: %s", audit["split"])


if __name__ == "__main__":
    main()

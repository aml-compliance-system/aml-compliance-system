"""
meta_learner.py
Meta-learner training and inference.

meta_learner_score       -> raw calibrated score (same scale the pipeline
                            thresholds were set on; unchanged behaviour).
meta_learner_score_prob  -> APPROXIMATE real-world probability, corrected
                            for negative down-sampling at training time.
"""
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold  #update

from src import config

# --- 1. Configuration ---
META_LEARNER_PATH = config.BATCH_MODELS_DIR / "meta_learner_calibrated.pkl"
META_LEARNER_META_PATH = META_LEARNER_PATH.with_suffix(".json")


# --- 2. Feature builder ---
_FEATURE_COLS = ["xgb_prob", "anomaly_score", "behavioral_score"]
_DEVIATION_COLS = [
    "amount_vs_own_mean", "amount_vs_own_median",
    "amount_zscore_vs_own", "velocity_vs_own_avg",
]
_GRAPH_COLS = ["hop1_count", "hop2_count", "bidir_count", "fan_score"]
_EXPECTED_FEATURES = _FEATURE_COLS + _DEVIATION_COLS + _GRAPH_COLS  #update


#update: aggregate across BOTH sender and receiver accounts so pure-receiver mules keep ML scores
def aggregate_account_day_features(tx_df: pd.DataFrame, date_col: str = "_graph_date") -> pd.DataFrame:
    agg_cols = _FEATURE_COLS + _DEVIATION_COLS
    work = tx_df.copy()
    for col in agg_cols:
        if col not in work.columns:
            work[col] = 0.0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)

    frames = []
    for acct_col in ["Account", "Account_duplicated_0", "Receiver_Account"]:
        if acct_col in work.columns:
            part = work[[date_col, acct_col] + agg_cols].rename(columns={acct_col: "Account"})
            frames.append(part)

    if not frames:
        raise ValueError("No valid sender/receiver account columns found in transaction DataFrame.")

    combined = pd.concat(frames, ignore_index=True)
    return combined.groupby([date_col, "Account"], as_index=False).agg(
        **{col: (col, "max") for col in agg_cols}
    )


#update: enforce exact feature schema instead of silently dropping missing columns
def _build_meta_features(df: pd.DataFrame, required_cols: list[str] | None = None) -> pd.DataFrame:
    cols = required_cols or _EXPECTED_FEATURES
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Meta-learner schema mismatch; missing required features: {missing}")
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()


# --- 3. Probability correction for negative down-sampling ---
def correct_for_negative_sampling(p, rate: float) -> np.ndarray:
    """Approximate: odds_true = rate * odds_sampled (exact only for
    account/day-level sampling; transaction-level sampling makes it a
    rough guide)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1 - 1e-9)
    return (rate * p) / (rate * p + (1.0 - p))


#update: load full metadata dict including saved training feature contract
def _load_metadata() -> dict:
    if META_LEARNER_META_PATH.exists():
        try:
            return json.loads(META_LEARNER_META_PATH.read_text())
        except (ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Corrupted metadata file at {META_LEARNER_META_PATH}") from exc
    return {"neg_sample_rate": 1.0, "features": _EXPECTED_FEATURES}


# --- 4. Inference ---
def predict_with_meta_learner(df: pd.DataFrame) -> pd.DataFrame:
    if not META_LEARNER_PATH.exists():
        raise FileNotFoundError(f"Model not found at {META_LEARNER_PATH}. Train it first!")

    meta = _load_metadata()  #update
    artifact = joblib.load(META_LEARNER_PATH)
    model = artifact["model"] if isinstance(artifact, dict) else artifact
    required_cols = meta.get("features") or meta.get("feature_columns")
    if isinstance(artifact, dict):
        required_cols = artifact["feature_columns"]
    X = _build_meta_features(df, required_cols=required_cols)

    df = df.copy()
    inputs = X if hasattr(model, "feature_names_in_") else X.to_numpy(dtype=np.float32)
    raw = model.predict_proba(inputs)[:, 1]
    df["meta_learner_score"] = raw
    df["meta_learner_score_prob"] = correct_for_negative_sampling(
        raw, float(meta.get("neg_sample_rate", 1.0))  #update
    )
    return df


# --- 5. Training ---
def train_meta_learner(
    scored_df: pd.DataFrame,
    label_col: str = "Is Laundering",
    group_col: str = "graph_date",  #update
    neg_sample_rate: float = 1.0,
):
    print(f"­ƒöº Training meta-learner on {len(scored_df)} rows...")

    X = _build_meta_features(scored_df, required_cols=_EXPECTED_FEATURES)  #update
    y = scored_df[label_col].astype(int).to_numpy()

    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos < 50:
        raise ValueError(f"Only {n_pos} positive rows; too few to train a reliable meta-learner.")

    raw_ratio = n_neg / max(n_pos, 1)
    scale_pos_weight = min(raw_ratio ** 0.7, 40.0)
    print(f"   {n_pos} pos, {n_neg} neg | scale_pos_weight={scale_pos_weight:.1f}")

    base_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=10, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        eval_metric="aucpr", tree_method="hist", random_state=42, n_jobs=-1,
    )

    #update: use GroupKFold across dates when >= 3 distinct days exist to prevent temporal leakage
    if group_col in scored_df.columns and scored_df[group_col].nunique() >= 3:
        print("   Wrapping in CalibratedClassifierCV (isotonic, GroupKFold cv=3)...")
        cv = GroupKFold(n_splits=3)
        model = CalibratedClassifierCV(base_model, method="isotonic", cv=cv)
        model.fit(X, y, groups=scored_df[group_col].to_numpy())
    else:
        print("   Wrapping in CalibratedClassifierCV (isotonic, cv=3)...")
        model = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
        model.fit(X, y)

    mean_pred = model.predict_proba(X)[:, 1].mean()
    print(f"   Post-calibration mean prob: {mean_pred:.4f} | "
          f"training base rate (sampled): {n_pos / len(y):.4f}")

    META_LEARNER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, META_LEARNER_PATH)
    META_LEARNER_META_PATH.write_text(json.dumps({
        "neg_sample_rate": float(neg_sample_rate),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "features": list(X.columns),
    }, indent=2))
    print(f"Ô£à Meta-learner saved to {META_LEARNER_PATH}")
    return model

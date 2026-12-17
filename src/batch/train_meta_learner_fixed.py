from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from .meta_learner import META_LEARNER_META_PATH, META_LEARNER_PATH, _EXPECTED_FEATURES, aggregate_account_day_features

META_FEATURE_COLS = _EXPECTED_FEATURES
from .nodes import graph_context_node, propagate_seed_hops


def _get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def train_meta_learner(
    scored_parquet: Path,
    train_start: str,
    train_end: str,
    cal_start: str,
    cal_end: str,
    neg_sample_rate: float = 0.05,
    random_seed: int = 42,
) -> None:
    df = pd.read_parquet(scored_parquet)
    date_col = "Transaction_Date" if "Transaction_Date" in df.columns else "Timestamp"
    df["_graph_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()

    t_start, t_end = pd.to_datetime(train_start), pd.to_datetime(train_end)
    c_start, c_end = pd.to_datetime(cal_start), pd.to_datetime(cal_end)

    if t_end >= c_start:
        raise ValueError(f"Leakage error: train_end ({train_end}) must precede cal_start ({cal_start}).")

    window_df = df[(df["_graph_date"] >= t_start) & (df["_graph_date"] <= c_end)].copy()

    # 1. Build full-graph topology on ALL transactions BEFORE negative sampling
    graph_out = graph_context_node({"final_df": window_df})["subgraph_data"]
    account_results = graph_out["account_results"]
    edges = graph_out["edges"]

    acct_scores = aggregate_account_day_features(window_df, date_col="_graph_date").rename(
        columns={"_graph_date": "graph_date"}
    )
    account_results = account_results.merge(acct_scores, on=["graph_date", "Account"], how="left")

    # Ground-truth account/day labels across both sender and receiver
    truth_frames = [window_df[["_graph_date", "Account", "Is Laundering"]]]
    if "Account_duplicated_0" in window_df.columns:
        truth_frames.append(
            window_df[["_graph_date", "Account_duplicated_0", "Is Laundering"]].rename(
                columns={"Account_duplicated_0": "Account"}
            )
        )
    labels = (
        pd.concat(truth_frames, ignore_index=True)
        .groupby(["_graph_date", "Account"], as_index=False)["Is Laundering"]
        .max()
        .rename(columns={"_graph_date": "graph_date", "Is Laundering": "label"})
    )

    account_results = account_results.merge(labels, on=["graph_date", "Account"], how="left")
    account_results["label"] = account_results["label"].fillna(0).astype(int)
    account_results = propagate_seed_hops(account_results, edges)

    # 2. Split strictly by time AFTER full-graph feature extraction
    train_rows = account_results[
        (account_results["graph_date"] >= t_start) & (account_results["graph_date"] <= t_end)
    ].copy()
    cal_rows = account_results[
        (account_results["graph_date"] >= c_start) & (account_results["graph_date"] <= c_end)
    ].copy()

    # 3. Sample negative account/day rows only in training set
    pos_train = train_rows[train_rows["label"] == 1]
    neg_train = train_rows[train_rows["label"] == 0].sample(
        frac=neg_sample_rate, random_state=random_seed
    )
    sampled_train = pd.concat([pos_train, neg_train], ignore_index=True).sample(
        frac=1.0, random_state=random_seed
    )

    for col in META_FEATURE_COLS:
        if col not in sampled_train.columns:
            sampled_train[col] = 0.0
        if col not in cal_rows.columns:
            cal_rows[col] = 0.0

    X_train = sampled_train[META_FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32)
    y_train = sampled_train["label"].to_numpy(dtype=int)

    X_cal = cal_rows[META_FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32)
    y_cal = cal_rows["label"].to_numpy(dtype=int)

    base_clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_seed)
    base_clf.fit(X_train, y_train)

    calibrated = CalibratedClassifierCV(estimator=base_clf, method="isotonic", cv="prefit")
    calibrated.fit(X_cal, y_cal)

    model_pkl_path = META_LEARNER_PATH
    model_meta_path = META_LEARNER_META_PATH
    model_pkl_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": calibrated,
            "feature_columns": list(META_FEATURE_COLS),
            "neg_sample_rate": float(neg_sample_rate),
        },
        model_pkl_path,
    )

    metadata = {
        "model_file": model_pkl_path.name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "train_date_range": [train_start, train_end],
        "calibration_date_range": [cal_start, cal_end],
        "neg_sample_rate": float(neg_sample_rate),
        "graph_built_before_sampling": True,
        "train_positives": int(len(pos_train)),
        "train_negatives_sampled": int(len(neg_train)),
        "calibration_rows": int(len(cal_rows)),
        "feature_columns": list(META_FEATURE_COLS),
    }
    model_meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved calibrated meta-learner and provenance metadata to {model_meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-parquet", type=Path, required=True)
    parser.add_argument("--train-start", type=str, required=True)
    parser.add_argument("--train-end", type=str, required=True)
    parser.add_argument("--cal-start", type=str, required=True)
    parser.add_argument("--cal-end", type=str, required=True)
    parser.add_argument("--neg-sample-rate", type=float, default=0.05)
    args = parser.parse_args()
    train_meta_learner(
        scored_parquet=args.scored_parquet,
        train_start=args.train_start,
        train_end=args.train_end,
        cal_start=args.cal_start,
        cal_end=args.cal_end,
        neg_sample_rate=args.neg_sample_rate,
    )
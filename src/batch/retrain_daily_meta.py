from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold
import xgboost as xgb

from src import config
from .meta_learner import (
    META_LEARNER_META_PATH,
    META_LEARNER_PATH,
    _EXPECTED_FEATURES,
    aggregate_account_day_features,
)
from .nodes import (
    customer_deviation_node,
    graph_context_node,
    propagate_seed_hops,
    run_anomaly_model,
    run_behavioral_model,
    run_xgboost_model,
)

EXTENDED_FEATURES = list(_EXPECTED_FEATURES) + [
    c for c in ["pass_through_score", "cycle_involvement", "seedless_motif_score"]
    if c not in _EXPECTED_FEATURES
]


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def _build_account_day_features_for_date(day_str: str, glob_pattern: str) -> pd.DataFrame:
    con = duckdb.connect(database=":memory:")
    try:
        df = con.execute(
            f"""
            SELECT *
            FROM read_parquet('{glob_pattern}')
            WHERE CAST(Timestamp AS DATE) = DATE '{day_str}'
            """
        ).df()
    finally:
        con.close()

    if df.empty:
        return pd.DataFrame()

    state = {"final_df": df, "history_parquet_path": glob_pattern}
    state.update(customer_deviation_node(state))

    ml_probs: dict = {}
    ml_probs.update(run_xgboost_model(state)["ml_probabilities"])
    ml_probs.update(run_anomaly_model(state)["ml_probabilities"])
    ml_probs.update(run_behavioral_model(state)["ml_probabilities"])
    graph_out = graph_context_node(state)["subgraph_data"]

    work = state["final_df"]
    date_col = "Transaction_Date" if "Transaction_Date" in work.columns else "Timestamp"
    work["_graph_date"] = pd.to_datetime(work[date_col], errors="coerce").dt.normalize()
    for k in ("xgb_prob", "anomaly_score", "behavioral_score"):
        work[k] = np.asarray(ml_probs[k], dtype=np.float32)

    acct_scores = aggregate_account_day_features(work, date_col="_graph_date").rename(
        columns={"_graph_date": "graph_date"}
    )
    account_results = graph_out["account_results"].merge(
        acct_scores, on=["graph_date", "Account"], how="left"
    )
    account_results = propagate_seed_hops(account_results, graph_out["edges"])

    truth_frames = [work[["_graph_date", "Account", "Is Laundering"]]]
    if "Account_duplicated_0" in work.columns:
        truth_frames.append(
            work[["_graph_date", "Account_duplicated_0", "Is Laundering"]].rename(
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
    return account_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-start", default="2022-10-01")
    parser.add_argument("--train-end", default="2022-10-22")
    parser.add_argument("--neg-sample-rate", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-parquet", type=Path, default=Path(".tmp/meta_train_oct01_22.parquet"))
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    if args.cache_parquet.exists() and not args.rebuild_cache:
        print(f"Loading cached daily feature dataset from {args.cache_parquet}...")
        train_df = pd.read_parquet(args.cache_parquet)
    else:
        glob_pattern = str(config.FINAL_DATA_DIR / "block_d_numerical_bucket_*.parquet").replace("\\", "/")
        all_dates = pd.date_range(args.train_start, args.train_end, freq="D").strftime("%Y-%m-%d").tolist()

        chunks = []
        for idx, d_str in enumerate(all_dates, 1):
            print(f"[{idx}/{len(all_dates)}] Extracting daily features for {d_str}...")
            day_df = _build_account_day_features_for_date(d_str, glob_pattern)
            if day_df.empty:
                continue
            for col in EXTENDED_FEATURES:
                if col not in day_df.columns:
                    day_df[col] = 0.0
            compact = day_df[["graph_date", "Account", "label"] + EXTENDED_FEATURES].copy()

            pos = compact[compact["label"] == 1]
            neg = compact[compact["label"] == 0].sample(
                frac=args.neg_sample_rate, random_state=args.seed + idx
            )
            chunks.append(pd.concat([pos, neg], ignore_index=True))

        train_df = pd.concat(chunks, ignore_index=True).sample(frac=1.0, random_state=args.seed)
        args.cache_parquet.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_parquet(args.cache_parquet, index=False)
        print(f"Cached extracted dataset to {args.cache_parquet}")

    X = train_df[EXTENDED_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = train_df["label"].astype(int).to_numpy()
    groups = train_df["graph_date"].astype(str).to_numpy()

    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    scale_pos_weight = min((n_neg / max(n_pos, 1)) ** 0.7, 40.0)
    print(f"Training XGBoost meta-learner on {n_pos} pos, {n_neg} neg (scale_pos_weight={scale_pos_weight:.2f})...")

    base_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=args.seed,
        n_jobs=-1,
    )

    cv_splits = list(GroupKFold(n_splits=3).split(X, y, groups=groups))
    model = CalibratedClassifierCV(base_model, method="isotonic", cv=cv_splits)
    model.fit(X, y)

    META_LEARNER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, META_LEARNER_PATH)

    META_LEARNER_META_PATH.write_text(
        json.dumps(
            {
                "neg_sample_rate": float(args.neg_sample_rate),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "features": EXTENDED_FEATURES,
                "train_date_range": [args.train_start, args.train_end],
                "history_window_days": 30,
                "graph_built_before_sampling": True,
                "git_commit": _git_commit(),
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved retrained meta-learner to {META_LEARNER_PATH} and metadata to {META_LEARNER_META_PATH}")


if __name__ == "__main__":
    main()
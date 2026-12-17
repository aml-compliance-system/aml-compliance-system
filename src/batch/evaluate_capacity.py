from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def evaluate_daily_capacity(
    eval_df: pd.DataFrame,
    capacities: tuple[int, ...] = (375, 500),
    label_col: str = "is_laundering_day",
) -> pd.DataFrame:
    """
    Compute daily Top-K precision, recall, and true positives across candidate
    scoring methods for a fixed daily analyst capacity.
    """
    df = eval_df.copy()
    df["graph_date"] = pd.to_datetime(df["graph_date"]).dt.normalize()

    if "weighted_avg_score" not in df.columns and {"xgb_prob", "anomaly_score", "behavioral_score"}.issubset(df.columns):
        df["weighted_avg_score"] = (
            0.50 * df["xgb_prob"] + 0.25 * df["anomaly_score"] + 0.25 * df["behavioral_score"]
        )

    candidates = [
        c for c in ["xgb_prob", "weighted_avg_score", "base_risk", "final_risk_score"]
        if c in df.columns
    ]

    rows = []
    total_positives = int(df[label_col].sum())

    for score_col in candidates:
        for k in capacities:
            daily_hits = 0
            daily_reviewed = 0
            for _, day_grp in df.groupby("graph_date"):
                top_k = day_grp.nlargest(k, score_col)
                daily_reviewed += len(top_k)
                daily_hits += int(top_k[label_col].sum())

            precision = daily_hits / daily_reviewed if daily_reviewed else 0.0
            recall = daily_hits / total_positives if total_positives else 0.0
            rows.append(
                {
                    "scorer": score_col,
                    "daily_capacity_K": k,
                    "total_reviewed": daily_reviewed,
                    "true_positives_caught": daily_hits,
                    "total_suspicious_account_days": total_positives,
                    "precision_at_K": round(precision, 4),
                    "recall_at_K": round(recall, 4),
                }
            )

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-parquet", type=Path, default=Path("eval_days.parquet"))
    args = parser.parse_args()
    evaluate_daily_capacity(pd.read_parquet(args.eval_parquet))
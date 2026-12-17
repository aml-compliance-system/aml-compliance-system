from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DEVIATION_COLUMNS = [
    "amount_vs_own_mean",
    "amount_vs_own_median",
    "amount_zscore_vs_own",
    "velocity_vs_own_avg",
]


def add_customer_deviation_features(
    df: pd.DataFrame,
    history_source: str | Path | pd.DataFrame | None = None,
    lookback_days: int = 30,
    min_history_days: int = 2,
) -> pd.DataFrame:
    """
    Compute customer deviation features strictly from transactions in
    [target_date - lookback_days, target_date - 1 day].
    """
    if df.empty:
        out = df.copy()
        for col in DEVIATION_COLUMNS:
            out[col] = pd.Series(dtype="float32")
        return out

    work = df.copy()
    date_col = "Transaction_Date" if "Transaction_Date" in work.columns else "Timestamp"
    amt_col = "Amount Paid" if "Amount Paid" in work.columns else "Amount Received"

    work["_dev_date"] = pd.to_datetime(work[date_col], errors="coerce").dt.normalize()
    work["_dev_amt"] = pd.to_numeric(work[amt_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    work["_row_idx"] = np.arange(len(work))

    min_date = work["_dev_date"].min()
    max_date = work["_dev_date"].max()
    hist_start = min_date - timedelta(days=int(lookback_days))

    if history_source is None:
        history_source = work[["Account", "_dev_date", "_dev_amt"]].rename(
            columns={"_dev_date": date_col, "_dev_amt": amt_col}
        )

    con = duckdb.connect(database=":memory:")
    try:
        con.register("target_txns", work[["_row_idx", "Account", "_dev_date", "_dev_amt"]])

        if isinstance(history_source, pd.DataFrame):
            h_df = history_source.copy()
            h_date_col = "Transaction_Date" if "Transaction_Date" in h_df.columns else "Timestamp"
            h_amt_col = "Amount Paid" if "Amount Paid" in h_df.columns else "Amount Received"
            h_df["_h_date"] = pd.to_datetime(h_df[h_date_col], errors="coerce").dt.normalize()
            h_df["_h_amt"] = pd.to_numeric(h_df[h_amt_col], errors="coerce").fillna(0.0).clip(lower=0.0)
            h_df = h_df[(h_df["_h_date"] >= hist_start) & (h_df["_h_date"] < max_date)][
                ["Account", "_h_date", "_h_amt"]
            ]
            con.register("hist_txns", h_df)
        else:
            path_str = str(history_source).replace("'", "''")
            reader = (
                f"read_parquet('{path_str}')"
                if path_str.endswith(".parquet")
                else f"read_csv_auto('{path_str}')"
            )
            columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall()}
            date_fields = [f'TRY_CAST("{name}" AS DATE)' for name in ("Transaction_Date", "Timestamp") if name in columns]
            amount_fields = [f'TRY_CAST("{name}" AS DOUBLE)' for name in ("Amount Paid", "Amount Received") if name in columns]
            if not date_fields or not amount_fields:
                raise ValueError("History needs a transaction date and amount column")
            date_sql = "COALESCE(" + ", ".join(date_fields + ["NULL"]) + ")"
            amount_sql = "COALESCE(" + ", ".join(amount_fields + ["0.0"]) + ")"
            con.execute(
                f"""
                CREATE TEMP VIEW hist_txns AS
                SELECT
                    CAST("Account" AS VARCHAR) AS Account,
                    {date_sql} AS _h_date,
                    GREATEST(0.0, {amount_sql}) AS _h_amt
                FROM {reader}
                WHERE {date_sql} >= DATE '{hist_start.strftime("%Y-%m-%d")}'
                  AND {date_sql} < DATE '{max_date.strftime("%Y-%m-%d")}'
                """
            )

        query = f"""
        WITH target_days AS (
            SELECT
                CAST(Account AS VARCHAR) AS acct,
                CAST(_dev_date AS DATE) AS t_date,
                COUNT(*) AS today_count
            FROM target_txns
            GROUP BY 1, 2
        ),
        daily_hist AS (
            SELECT
                CAST(Account AS VARCHAR) AS acct,
                CAST(_h_date AS DATE) AS h_date,
                COUNT(*) AS day_tx_count
            FROM hist_txns
            GROUP BY 1, 2
        ),
        vel_stats AS (
            SELECT
                td.acct,
                td.t_date,
                td.today_count,
                CASE
                    WHEN COUNT(dh.h_date) >= {int(min_history_days)}
                    THEN CAST(SUM(dh.day_tx_count) AS DOUBLE) / COUNT(dh.h_date)
                    ELSE NULL
                END AS avg_daily_tx
            FROM target_days td
            LEFT JOIN daily_hist dh
                ON td.acct = dh.acct
               AND dh.h_date >= td.t_date - INTERVAL '{int(lookback_days)} days'
               AND dh.h_date < td.t_date
            GROUP BY 1, 2, 3
        ),
        amt_stats AS (
            SELECT
                td.acct,
                td.t_date,
                COUNT(h._h_amt) AS hist_n,
                AVG(h._h_amt) AS mean_amt,
                MEDIAN(h._h_amt) AS median_amt,
                STDDEV_SAMP(h._h_amt) AS std_amt
            FROM target_days td
            LEFT JOIN hist_txns h
                ON td.acct = CAST(h.Account AS VARCHAR)
               AND CAST(h._h_date AS DATE) >= td.t_date - INTERVAL '{int(lookback_days)} days'
               AND CAST(h._h_date AS DATE) < td.t_date
            GROUP BY 1, 2
        )
        SELECT
            t._row_idx,
            CASE
                WHEN a.mean_amt IS NOT NULL AND a.mean_amt > 0
                THEN t._dev_amt / a.mean_amt
                ELSE 1.0
            END AS amount_vs_own_mean,
            CASE
                WHEN a.median_amt IS NOT NULL AND a.median_amt > 0
                THEN t._dev_amt / a.median_amt
                ELSE 1.0
            END AS amount_vs_own_median,
            CASE
                WHEN a.std_amt IS NOT NULL AND a.std_amt > 1e-6
                THEN (t._dev_amt - a.mean_amt) / a.std_amt
                ELSE 0.0
            END AS amount_zscore_vs_own,
            CASE
                WHEN v.avg_daily_tx IS NOT NULL AND v.avg_daily_tx > 0
                THEN CAST(v.today_count AS DOUBLE) / v.avg_daily_tx
                ELSE 1.0
            END AS velocity_vs_own_avg
        FROM target_txns t
        LEFT JOIN amt_stats a
            ON CAST(t.Account AS VARCHAR) = a.acct
           AND CAST(t._dev_date AS DATE) = a.t_date
        LEFT JOIN vel_stats v
            ON CAST(t.Account AS VARCHAR) = v.acct
           AND CAST(t._dev_date AS DATE) = v.t_date
        ORDER BY t._row_idx ASC
        """
        stats_df = con.execute(query).df()
    finally:
        con.close()

    work["amount_vs_own_mean"] = stats_df["amount_vs_own_mean"].clip(0.0, 50.0).astype("float32").values
    work["amount_vs_own_median"] = stats_df["amount_vs_own_median"].clip(0.0, 50.0).astype("float32").values
    work["amount_zscore_vs_own"] = stats_df["amount_zscore_vs_own"].clip(-10.0, 25.0).astype("float32").values
    work["velocity_vs_own_avg"] = stats_df["velocity_vs_own_avg"].clip(0.0, 50.0).astype("float32").values

    return work.drop(columns=["_dev_date", "_dev_amt", "_row_idx"])
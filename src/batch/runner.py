import os
import json
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import duckdb
import pandas as pd

from src import config

# update: bind directly to config.py single source of truth
FINAL_DATA_DIR = config.FINAL_DATA_DIR  # update
FINAL_GLOB = Path(config.FINAL_GLOB).as_posix()  # update
AUTOENCODER_MODEL_DIR = config.AUTOENCODER_MODEL_DIR  # update
OUTPUT_ROOT = config.OUTPUT_ROOT  # update
TEMP_ROOT = config.TEMP_ROOT  # update


def build_daily_parquet(run_date, input_path=None) -> Path:
    """
    Build the pipeline input from either a single parquet file (input_path)
    or all 64 Final buckets. If run_date is given, keep only that day.
    """
    if input_path:
        src_file = Path(input_path).expanduser().resolve()
        if not src_file.is_file():
            raise FileNotFoundError(f"Input file not found: {src_file}")
        source = src_file.as_posix()
        label = run_date or src_file.stem
        print(f"✅ Using single input file: {src_file}")
    else:
        parquet_files = sorted(
            FINAL_DATA_DIR.glob("block_d_numerical_bucket_*.parquet")
        )
        if not parquet_files:
            raise FileNotFoundError(
                "\nFINDETECT Final dataset was not found.\n"
                f"Expected directory: {FINAL_DATA_DIR}\n\n"
                "Set the FINDETECT_FINAL_DATA_DIR environment variable, "
                "or use --input path/to/file.parquet"
            )
        source = FINAL_GLOB
        label = run_date
        print(f"✅ Final dataset directory: {FINAL_DATA_DIR}")
        print(f"✅ Final parquet files found: {len(parquet_files)}")

    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=f"final_{label}_", suffix=".parquet", dir=TEMP_ROOT, delete=False) as temp:
        daily_path = Path(temp.name)

    print(f"\n--- PREPARING INPUT: {label} ---")

    con = duckdb.connect()
    source_sql = source.replace("'", "''")
    daily_sql = daily_path.as_posix().replace("'", "''")
    con.execute("PRAGMA preserve_insertion_order=false")

    # Only add derived columns that the file does not already have
    existing = {
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{source_sql}')"
        ).fetchall()
    }

    # update: deterministic CASE mapping matching nodes._PAYMENT_FORMAT_MAP exactly
    derived = {
        "hour_of_day":
            """CAST(date_part('hour', CAST("Timestamp" AS TIMESTAMP)) AS FLOAT)""",
        "currency_mismatch":
            """CAST("Receiving Currency" != "Payment Currency" AS FLOAT)""",
        "same_bank":
            """CAST("From Bank" = "To Bank" AS FLOAT)""",
        "payment_format_hash":
            """CAST(CASE "Payment Format"
                WHEN 'Reinvestment' THEN 0
                WHEN 'Cheque' THEN 1
                WHEN 'Credit Card' THEN 2
                WHEN 'ACH' THEN 3
                WHEN 'Cash' THEN 4
                WHEN 'Wire' THEN 5
                WHEN 'Bitcoin' THEN 6
                ELSE -1
            END AS FLOAT)""",  # update
    }

    extra = ",\n".join(
        f"{expr} AS {name}"
        for name, expr in derived.items()
        if name not in existing
    )
    select_extra = f",\n{extra}" if extra else ""

    where = (
        f"""WHERE CAST("Timestamp" AS DATE) = DATE '{run_date}'"""
        if run_date else ""
    )

    con.execute(f"""
        COPY (
            SELECT *{select_extra}
            FROM read_parquet('{source_sql}')
            {where}
        ) TO '{daily_sql}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    stats = con.execute(f"""
        SELECT
            COUNT(*) AS rows,
            MIN("Timestamp") AS first_timestamp,
            MAX("Timestamp") AS last_timestamp
        FROM read_parquet('{daily_sql}')
    """).df()

    con.close()

    print(stats.to_string(index=False))

    if stats.loc[0, "rows"] == 0:
        daily_path.unlink()
        raise ValueError(f"No transactions found for {label}")

    print(f"✅ Input parquet created: {daily_path}")
    return daily_path


def save_outputs(run_label: str, final_state: dict, input_parquet=None):
    output_dir = OUTPUT_ROOT / run_label
    output_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------
    # Account/day risk results
    # -----------------------------------------
    risk_scores = final_state.get("risk_scores")

    if isinstance(risk_scores, pd.DataFrame):
        risk_path = output_dir / "risk_scores.parquet"
        risk_scores.to_parquet(risk_path, index=False)
        print(f"✅ Risk scores saved: {risk_path}")

    # -----------------------------------------
    # SAR reports
    # -----------------------------------------
    reports = final_state.get("sar_reports", [])
    reports_path = output_dir / "sar_reports.jsonl"
    alerts = final_state.get("final_insights", [])

    with open(reports_path, "w", encoding="utf-8") as f:
        for i, report in enumerate(reports, start=1):
            record = {
                "report_id": i,
                "graph_date": run_label,
                "report": report,
            }
            if i <= len(alerts):
                record["account"] = str(alerts[i - 1]["Account"])
                record["graph_date"] = str(alerts[i - 1]["graph_date"])
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"✅ SAR reports saved: {reports_path}")

    # -----------------------------------------
    # Small execution summary
    # -----------------------------------------
    summary = {
        "graph_date": run_label,
        "sar_report_count": len(reports),
    }

    # Record the transactions source so the agent/CLI can re-query evidence for
    # this run after a restart.
    if input_parquet:
        summary["input_parquet"] = str(input_parquet)

    if isinstance(risk_scores, pd.DataFrame):
        summary["account_day_rows"] = len(risk_scores)

        if "investigation_flag" in risk_scores.columns:
            summary["investigation_cases"] = int(
                risk_scores["investigation_flag"].sum()
            )

        if "is_high_risk_seed" in risk_scores.columns:
            summary["high_risk_seeds"] = int(
                risk_scores["is_high_risk_seed"].sum()
            )

        if "received_from_high_risk" in risk_scores.columns:
            summary["direct_exposed_receivers"] = int(
                risk_scores["received_from_high_risk"].sum()
            )

        if "decision" in risk_scores.columns:
            summary["decision_counts"] = risk_scores["decision"].value_counts().to_dict()

    summary_path = output_dir / "summary.json"
    temporary_summary = summary_path.with_suffix(".tmp")
    temporary_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary_summary.replace(summary_path)

    print("\n=== SUMMARY ===")
    for key, value in summary.items():
        print(f"{key}: {value}")


def run_batch(prepared_path: Path, input_path: str | Path | None = None) -> dict:
    from .LangGraph import app

    # The configured Lakehouse buckets contain prior days even for a one-day run.
    history = config.BATCH_HISTORY_PARQUET
    if not history:
        history = input_path or FINAL_GLOB
    state = {"final_parquet_path": str(prepared_path)}
    if history:
        state["history_parquet_path"] = str(Path(history).expanduser().resolve())
    return app.invoke(state)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--date",
        default=None,
        help="Date in YYYY-MM-DD format (optional when --input is used)"
    )

    parser.add_argument(
        "--input",
        default=None,
        help="Path to a single parquet file to use instead of the 64 buckets"
    )

    args = parser.parse_args()

    if not args.date and not args.input:
        parser.error(
            "Provide --date YYYY-MM-DD and/or --input path/to/file.parquet"
        )

    if args.date:
        try:
            datetime.strptime(args.date, "%Y-%m-%d")
        except ValueError:
            parser.error(
                f"--date must be a real date like 2022-10-24, got: {args.date}"
            )

    run_date = args.date
    run_label = args.date or Path(args.input).stem

    # Validate the frozen Final64 Autoencoder package.
    required_autoencoder_files = [
        "autoencoder_final64_fixed.keras",
        "preprocessing_and_scoring_final64.joblib",
        "metadata_final64.json",
    ]

    missing_autoencoder_files = [
        filename
        for filename in required_autoencoder_files
        if not (AUTOENCODER_MODEL_DIR / filename).is_file()
    ]

    if missing_autoencoder_files:
        raise FileNotFoundError(
            "\nAutoencoder Final64 package is incomplete.\n"
            f"Model directory: {AUTOENCODER_MODEL_DIR}\n"
            f"Missing files: {missing_autoencoder_files}\n"
        )

    # Pass the resolved path to the anomaly node.
    os.environ["AUTOENCODER_MODEL_DIR"] = str(AUTOENCODER_MODEL_DIR)

    print(f"✅ Autoencoder model directory: {AUTOENCODER_MODEL_DIR}")

    daily_path = build_daily_parquet(run_date, args.input)

    print("\n🚀 Starting FINDETECT pipeline...")

    try:
        final_state = run_batch(daily_path, args.input)
        print(f"\n✅ PIPELINE FINISHED FOR {run_label}")

        # Scheduled bucket runs keep their exact evidence beside the saved decisions.
        if args.input:
            evidence = Path(args.input).expanduser().resolve()
        else:
            evidence = OUTPUT_ROOT / run_label / "transactions.parquet"
            evidence.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(daily_path), str(evidence))
        save_outputs(run_label, final_state, input_parquet=evidence)
    finally:
        daily_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
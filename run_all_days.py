"""Process newly available Lakehouse days through the batch pipeline."""
import json
import subprocess
import sys

import duckdb

from src.config import FINAL_GLOB, OUTPUT_ROOT, REPO_ROOT


def get_all_dates():
    with duckdb.connect() as con:
        rows = con.execute("""
            SELECT DISTINCT CAST("Timestamp" AS DATE) AS run_date
            FROM read_parquet(?)
            WHERE "Timestamp" IS NOT NULL
            ORDER BY run_date
        """, [FINAL_GLOB]).fetchall()
    return [day.isoformat() for (day,) in rows]


def is_completed(run_date):
    output_dir = OUTPUT_ROOT / run_date
    summary_path = output_dir / "summary.json"
    risk_path = output_dir / "risk_scores.parquet"
    sar_path = output_dir / "sar_reports.jsonl"

    if not (summary_path.exists() and risk_path.exists() and sar_path.exists()):
        return False

    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        return summary.get("graph_date") == run_date and "decision_counts" in summary
    except Exception:
        return False


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    dates = get_all_dates()
    if not dates:
        print("No transaction dates found.")
        return

    print(f"FINDETECT full run: {len(dates)} day(s)")
    print(f"First date: {dates[0]}")
    print(f"Last date : {dates[-1]}")
    print("=" * 60)

    completed_before = sum(is_completed(d) for d in dates)
    print(f"Already completed: {completed_before}/{len(dates)}")
    print("=" * 60)

    for i, run_date in enumerate(dates, start=1):
        print("\n\n" + "=" * 60)
        print(f"DAY {i}/{len(dates)} | {run_date}")
        print("=" * 60)

        if is_completed(run_date):
            print(f"⏭️ {run_date} already completed — skipping.")
            continue


        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.batch.runner",
                "--date",
                run_date,
            ],
            cwd=str(REPO_ROOT),
        )

        if result.returncode != 0:
            print("\n❌ FULL RUN STOPPED")
            print(f"Failed date: {run_date}")
            print("Fix the error, then run run_all_days.py again.")
            sys.exit(result.returncode)

        if not is_completed(run_date):
            raise RuntimeError(f"{run_date} finished but expected output files were not found.")

        completed_now = sum(is_completed(d) for d in dates)
        print(f"\n✅ Progress: {completed_now}/{len(dates)} days complete")

    print("\n" + "=" * 60)
    print("🎉 ALL FINAL DATA DAYS COMPLETED")
    print(f"Total days: {len(dates)}")
    print(f"Output: {OUTPUT_ROOT}")
    print("=" * 60)


if __name__ == "__main__":
    main()

"""Refresh the indexed live history from finalized Lakehouse payments."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import duckdb

from src import config
from .history import LOOKBACK, SCHEMA, currency_code


def refresh_history(source: str, output: Path, until: datetime) -> int:
    start = until - LOOKBACK
    with duckdb.connect() as lake:
        lake.execute("SET TimeZone = 'UTC'")
        rows = lake.execute(
            """
            SELECT CAST("Account" AS VARCHAR), upper(trim("Payment Currency")),
                   epoch_us(TRY_CAST("Timestamp" AS TIMESTAMPTZ)),
                   TRY_CAST("Amount Paid" AS DOUBLE)
            FROM read_parquet(?)
            WHERE TRY_CAST("Timestamp" AS TIMESTAMPTZ) >= ?
              AND TRY_CAST("Timestamp" AS TIMESTAMPTZ) < ?
              AND "Account" IS NOT NULL AND trim("Payment Currency") <> ''
              AND TRY_CAST("Amount Paid" AS DOUBLE) >= 0
              AND isfinite(TRY_CAST("Amount Paid" AS DOUBLE))
            """,
            [source, start, until],
        )
        page = rows.fetchmany(10_000)
        if not page:
            raise ValueError("No history in the selected 30-day window")
        output.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(output)) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)
            with db:
                db.execute("DELETE FROM spending")
                count = 0
                while page:
                    db.executemany(
                        "INSERT INTO spending VALUES (?, ?, ?, ?)",
                        ((sender, currency_code(currency), timestamp, amount) for sender, currency, timestamp, amount in page),
                    )
                    count += len(page)
                    page = rows.fetchmany(10_000)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=config.FINAL_GLOB, help="Lakehouse Parquet file or glob")
    parser.add_argument("--until", type=datetime.fromisoformat, help="Window end in UTC (default: now)")
    args = parser.parse_args()
    until = args.until or datetime.now(timezone.utc)
    if until.tzinfo is None:
        until = until.replace(tzinfo=timezone.utc)
    count = refresh_history(args.input, config.REALTIME_HISTORY_DB, until)
    print(f"Refreshed {count:,} payments in {config.REALTIME_HISTORY_DB}")


if __name__ == "__main__":
    main()

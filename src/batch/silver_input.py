"""Build the batch feature Parquet from an exported Fabric Silver table.

Reads a local export of the Lakehouse ``CleanTransactions`` shortcut
(Parquet, CSV, or JSON, single file/folder/glob), removes replay duplicates by
``EventId``, expands ``FeaturesJson`` into the numerical columns the models
expect, and writes a Parquet file that ``python -m src.batch.runner --input``
can consume.

Export the Silver table from Fabric first (for example from a notebook:
``spark.read.table("CleanTransactions").write.mode("overwrite").parquet(...)``
under the Lakehouse ``Files`` area, then download it), then run:

    python -m src.batch.silver_input --input silver_export/ --date 2022-10-23
    python -m src.batch.runner --date 2022-10-23 --input data/processed/silver_batch_2022-10-23.parquet
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

import duckdb

from src import config
from src.realtime.features import PAYMENT_FORMAT_CODES, XGB_FEATURES

DERIVED = {
    "Amount Paid", "Amount Received", "hour_of_day",
    "currency_mismatch", "same_bank", "payment_format_hash",
}
FEATURE_COLUMNS = tuple(name for name in XGB_FEATURES if name not in DERIVED)
SILVER_COLUMNS = {
    "EventId", "EventTime", "SenderAccount", "ReceiverAccount", "FromBank", "ToBank",
    "AmountPaid", "AmountReceived", "PaymentCurrency", "ReceivingCurrency",
    "PaymentFormat", "FeaturesJson",
}


def _escape(value: str) -> str:
    return value.replace("'", "''")


def reader_sql(input_path: str | Path) -> str:
    """Return the DuckDB table function that reads an exported Silver source."""
    text = str(input_path).strip()
    if not text:
        raise ValueError("Input path is empty")
    path = Path(text)
    if path.is_dir():
        for pattern, function in (
            ("*.parquet", "read_parquet"),
            ("*.csv", "read_csv_auto"),
            ("*.json", "read_json_auto"),
            ("*.jsonl", "read_json_auto"),
            ("*.ndjson", "read_json_auto"),
        ):
            if any(path.glob(pattern)):
                glob = (path / pattern).as_posix()
                return f"{function}('{_escape(glob)}', header=true)" if function == "read_csv_auto" else f"{function}('{_escape(glob)}')"
        raise FileNotFoundError(f"No .parquet, .csv, or .json files found in {path}")
    if any(char in text for char in "*?["):
        lower = text.lower()
        if lower.endswith(".csv"):
            return f"read_csv_auto('{_escape(text)}', header=true)"
        if lower.endswith((".json", ".jsonl", ".ndjson")):
            return f"read_json_auto('{_escape(text)}')"
        return f"read_parquet('{_escape(text)}')"
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return f"read_parquet('{_escape(path.as_posix())}')"
    if suffix == ".csv":
        return f"read_csv_auto('{_escape(path.as_posix())}', header=true)"
    if suffix in {".json", ".jsonl", ".ndjson"}:
        return f"read_json_auto('{_escape(path.as_posix())}')"
    raise ValueError(f"Unsupported input format '{suffix}'; use Parquet, CSV, or JSON")


def _select_sql(run_date: date | None) -> str:
    feature_sql = ",\n        ".join(
        "TRY_CAST(json_extract_string(TRY_CAST(FeaturesJson AS JSON), "
        f"'$.{name}') AS DOUBLE) AS \"{name}\""
        for name in FEATURE_COLUMNS
    )
    format_cases = "\n                ".join(
        f"WHEN '{name}' THEN {code}" for name, code in PAYMENT_FORMAT_CODES.items()
    )
    where_sql = ""
    if run_date is not None:
        where_sql = (
            f"\n        WHERE CAST(TRY_CAST(EventTime AS TIMESTAMPTZ) AS DATE) = DATE '{run_date.isoformat()}'"
        )
    return f"""
        SELECT
            CAST(EventId AS VARCHAR) AS "EventId",
            CAST(TRY_CAST(EventTime AS TIMESTAMPTZ) AS TIMESTAMP) AS "Timestamp",
            CAST(SenderAccount AS VARCHAR) AS "Account",
            CAST(ReceiverAccount AS VARCHAR) AS "Account_duplicated_0",
            CAST(FromBank AS VARCHAR) AS "From Bank",
            CAST(ToBank AS VARCHAR) AS "To Bank",
            TRY_CAST(AmountPaid AS DOUBLE) AS "Amount Paid",
            TRY_CAST(AmountReceived AS DOUBLE) AS "Amount Received",
            CAST(PaymentCurrency AS VARCHAR) AS "Payment Currency",
            CAST(ReceivingCurrency AS VARCHAR) AS "Receiving Currency",
            CAST(PaymentFormat AS VARCHAR) AS "Payment Format",
            {feature_sql},
            CAST(date_part('hour', TRY_CAST(EventTime AS TIMESTAMPTZ)) AS FLOAT) AS hour_of_day,
            CAST(CAST(PaymentCurrency AS VARCHAR) <> CAST(ReceivingCurrency AS VARCHAR) AS FLOAT) AS currency_mismatch,
            CAST(CAST(FromBank AS VARCHAR) = CAST(ToBank AS VARCHAR) AS FLOAT) AS same_bank,
            CAST(CASE CAST(PaymentFormat AS VARCHAR)
                {format_cases}
                ELSE -1
            END AS FLOAT) AS payment_format_hash
        FROM silver_dedup{where_sql}
        ORDER BY TRY_CAST(EventTime AS TIMESTAMPTZ) ASC, CAST(EventId AS VARCHAR) ASC
    """


def build_silver_batch_parquet(input_path: str | Path, output_path: str | Path,
                               run_date: date | str | None = None) -> dict:
    """Deduplicate Silver payments by EventId and write the batch input Parquet."""
    if isinstance(run_date, str):
        run_date = date.fromisoformat(run_date)
    reader = reader_sql(input_path)
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    escaped_destination = _escape(destination.as_posix())

    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall()}
        missing = sorted(SILVER_COLUMNS - columns)
        if missing:
            raise ValueError(f"Silver export is missing required columns: {', '.join(missing)}")
        con.execute(f"CREATE TEMP VIEW silver_raw AS SELECT * FROM {reader}")
        input_rows = con.execute("SELECT COUNT(*) FROM silver_raw").fetchone()[0]
        blank_event_ids = con.execute(
            "SELECT COUNT(*) FROM silver_raw "
            "WHERE EventId IS NULL OR trim(CAST(EventId AS VARCHAR)) = ''"
        ).fetchone()[0]
        con.execute("""
            CREATE TEMP VIEW silver_dedup AS
            SELECT * EXCLUDE (_rn) FROM (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY CAST(EventId AS VARCHAR)
                           ORDER BY TRY_CAST(EventTime AS TIMESTAMPTZ) ASC NULLS LAST,
                                    CAST(EventTime AS VARCHAR) ASC,
                                    CAST(FeaturesJson AS VARCHAR) ASC
                       ) AS _rn
                FROM silver_raw
                WHERE EventId IS NOT NULL AND trim(CAST(EventId AS VARCHAR)) <> ''
            )
            WHERE _rn = 1
        """)
        deduped_rows = con.execute("SELECT COUNT(*) FROM silver_dedup").fetchone()[0]
        con.execute(
            f"COPY ({_select_sql(run_date)}) TO '{escaped_destination}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        rows, first_timestamp, last_timestamp = con.execute(
            f"SELECT COUNT(*), MIN(\"Timestamp\"), MAX(\"Timestamp\") "
            f"FROM read_parquet('{escaped_destination}')"
        ).fetchone()
        return {
            "input_rows": int(input_rows),
            "blank_event_ids": int(blank_event_ids),
            "duplicates_removed": int(input_rows - blank_event_ids - deduped_rows),
            "deduped_rows": int(deduped_rows),
            "rows": int(rows),
            "first_timestamp": first_timestamp,
            "last_timestamp": last_timestamp,
            "output": str(destination),
        }
    finally:
        con.close()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                        help="Exported CleanTransactions file, folder, or glob (Parquet/CSV/JSON)")
    parser.add_argument("--output", default=None,
                        help="Output Parquet path (default: data/processed/silver_batch_<date|label>.parquet)")
    parser.add_argument("--date", type=date.fromisoformat, default=None,
                        help="Keep only payments whose EventTime falls on this UTC day (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.output:
        output = Path(args.output)
    else:
        input_path = Path(args.input)
        label = args.date.isoformat() if args.date else (input_path.stem or "export")
        if any(char in label for char in "*?[]") or not label:
            label = "export"
        output = config.DATA_ROOT / f"silver_batch_{label}.parquet"

    try:
        stats = build_silver_batch_parquet(args.input, output, args.date)
    except (duckdb.Error, FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"Input rows: {stats['input_rows']:,} | deduplicated by EventId: {stats['deduped_rows']:,} "
          f"({stats['duplicates_removed']:,} duplicate(s) removed)")
    print(f"Rows written: {stats['rows']:,} | first={stats['first_timestamp']} | last={stats['last_timestamp']}")
    print(f"Output parquet: {stats['output']}")
    if stats["rows"]:
        date_arg = f"--date {args.date.isoformat()} " if args.date else ""
        print(f"Next: python -m src.batch.runner {date_arg}--input \"{stats['output']}\"")


if __name__ == "__main__":
    main()

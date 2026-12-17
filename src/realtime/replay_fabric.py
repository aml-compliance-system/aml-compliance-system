"""Replay an ordered day of Parquet payments to a Fabric custom endpoint."""
import argparse
from datetime import date, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import sleep

import duckdb

from src import config
from .features import XGB_FEATURES

DEFAULT_INPUT = config.REPO_ROOT / "data" / "processed" / "prod_sample_oct23_25.parquet"
PAYMENT_COLUMNS = {
    "sender_account": "Account",
    "receiver_account": "Account_duplicated_0",
    "from_bank": "From Bank",
    "to_bank": "To Bank",
    "amount_paid": "Amount Paid",
    "amount_received": "Amount Received",
    "payment_currency": "Payment Currency",
    "receiving_currency": "Receiving Currency",
    "payment_format": "Payment Format",
}
DERIVED = {"Amount Paid", "Amount Received", "hour_of_day", "currency_mismatch", "same_bank", "payment_format_hash"}
FEATURE_COLUMNS = tuple(name for name in XGB_FEATURES if name not in DERIVED)


def replay_rows(path: Path, day: date, dataset_id: str, limit: int, offset: int):
    with duckdb.connect() as db:
        db.execute("SET TimeZone = 'UTC'")
        columns = {row[0] for row in db.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()}
        missing = {"Timestamp", *PAYMENT_COLUMNS.values()} - columns
        if missing:
            raise ValueError(f"Parquet is missing payment columns: {', '.join(sorted(missing))}")
        feature_names = [name for name in FEATURE_COLUMNS if name in columns]
        payments_sql = ", ".join(f'CAST("{name}" AS VARCHAR)' for name in PAYMENT_COLUMNS.values())
        features_sql = "".join(f', TRY_CAST("{name}" AS DOUBLE)' for name in feature_names)
        rows = db.execute(
            f"""
            SELECT file_row_number, TRY_CAST("Timestamp" AS TIMESTAMPTZ) AS event_time,
                   {payments_sql}{features_sql}
            FROM read_parquet(?, file_row_number = true)
            WHERE TRY_CAST("Timestamp" AS DATE) = ?
            ORDER BY event_time, file_row_number
            LIMIT ? OFFSET ?
            """,
            [str(path), day, limit, offset],
        )
        while page := rows.fetchmany(1024):
            for row_number, event_time, *values in page:
                fields = dict(zip(PAYMENT_COLUMNS, values))
                features = {
                    name: value
                    for name, value in zip(feature_names, values[len(PAYMENT_COLUMNS):])
                    if value is not None and isfinite(value)
                }
                event_id = sha256(f"{dataset_id}:{row_number}".encode()).hexdigest()
                yield {
                    "event_id": event_id,
                    "event_time": event_time.astimezone(timezone.utc).isoformat(),
                    **fields,
                    "features": features,
                }


def send_events(
    events, connection_string: str, hub_name: str | None, interval: float, offset: int, batch_size: int = 1
):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    try:
        from azure.eventhub import EventData, EventHubProducerClient, TransportType
    except ImportError as exc:
        raise RuntimeError("Install azure-eventhub to send to Fabric") from exc

    completed = 0
    try:
        with EventHubProducerClient.from_connection_string(
            connection_string, eventhub_name=hub_name,
            transport_type=TransportType.AmqpOverWebsocket,
        ) as producer:
            def send(batch):
                nonlocal completed
                if completed and interval:
                    sleep(interval)
                producer.send_batch(batch, timeout=30)
                before = completed
                completed += len(batch)
                if completed // 100 > before // 100:
                    print(f"Acknowledged {completed:,} events; next --offset {offset + completed}", file=sys.stderr)

            batch = None
            for payload in events:
                event = EventData(json.dumps(payload, allow_nan=False))
                event.content_type = "application/json"
                event.message_id = payload["event_id"]
                if batch_size == 1:
                    send([event])
                    continue

                if batch is None:
                    batch = producer.create_batch()
                try:
                    batch.add(event)
                except ValueError:
                    # Flush when the SDK's byte limit is reached before the event limit.
                    if not len(batch):
                        raise
                    send(batch)
                    batch = producer.create_batch()
                    batch.add(event)
                if len(batch) >= batch_size:
                    send(batch)
                    batch = None

            if batch:
                send(batch)
    except Exception as exc:
        raise RuntimeError(
            f"Replay interrupted ({type(exc).__name__}: {exc}); resume with --offset {offset + completed} "
            "using the same input and dataset ID"
        ) from None
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--date", type=date.fromisoformat, default=date(2022, 10, 23))
    parser.add_argument("--dataset-id", help="Stable name for this immutable Parquet file (default: filename stem)")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1, help="Maximum payments per send")
    parser.add_argument("--interval", type=float, default=0.25, help="Seconds between sends")
    parser.add_argument("--dry-run", action="store_true", help="Print NDJSON without sending")
    args = parser.parse_args()
    if args.limit < 1 or args.batch_size < 1 or args.offset < 0 or not isfinite(args.interval) or args.interval < 0:
        parser.error("Use a positive limit and batch size, nonnegative offset, and finite nonnegative interval")

    events = replay_rows(args.input, args.date, args.dataset_id or args.input.stem, args.limit, args.offset)
    try:
        if args.dry_run:
            count = 0
            for event in events:
                print(json.dumps(event, allow_nan=False))
                count += 1
        else:
            connection = os.environ.get("FINDETECT_EVENTSTREAM_CONNECTION_STRING", "").strip()
            hub = os.environ.get("FINDETECT_EVENTSTREAM_HUB_NAME") or None
            if not connection:
                parser.error("Set FINDETECT_EVENTSTREAM_CONNECTION_STRING from the Fabric source")
            count = send_events(events, connection, hub, args.interval, args.offset, args.batch_size)
    except (duckdb.Error, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        events.close()

    if not count:
        parser.exit(1, "No replay rows matched the selected date and offset\n")
    print(f"{'Previewed' if args.dry_run else 'Acknowledged'} {count:,} events.", file=sys.stderr)


if __name__ == "__main__":
    main()

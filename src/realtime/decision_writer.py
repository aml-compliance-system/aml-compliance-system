"""Score new Silver payments with the Fast Lane API and publish Gold decisions.

Reads deduplicated payments from the Eventhouse ``UniqueCleanTransactions``
materialized view, sends each one to ``POST /realtime/score`` on the local Fast
Lane API, and ingests the returned decision into ``RealtimeDecisions`` using the
``RealtimeDecisionsJson`` mapping created by ``docs/fabric/setup.kql``.

Run from the repository root:

    python -m src.realtime.decision_writer --date 2022-10-23 --limit 100
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import json
from math import isfinite
import os
import sys
import time
from urllib import error, request

from .features import XGB_FEATURES

# Values the API derives itself; only the remaining features come from FeaturesJson.
DERIVED = {
    "Amount Paid", "Amount Received", "hour_of_day",
    "currency_mismatch", "same_bank", "payment_format_hash",
}
API_FEATURES = tuple(name for name in XGB_FEATURES if name not in DERIVED)
VALID_DECISIONS = {"STOP", "FLAG", "CONTINUE"}


class InvalidPayment(ValueError):
    """A single payment cannot be scored because its payload is incomplete/invalid."""


class FastLaneUnavailable(RuntimeError):
    """The Fast Lane API is unreachable or returned an authentication/server error."""


def iso_utc(value) -> str:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_features(features_json) -> dict:
    raw = features_json
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise InvalidPayment("FeaturesJson is empty")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InvalidPayment(f"FeaturesJson is not valid JSON: {exc.msg}") from None
    if not isinstance(raw, dict):
        raise InvalidPayment("FeaturesJson is not a JSON object")

    features = {}
    problems = []
    for name in API_FEATURES:
        value = raw.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{name}={'missing' if name not in raw else 'not numeric'}")
            continue
        number = float(value)
        if not isfinite(number):
            problems.append(f"{name}=not finite")
            continue
        features[name] = number
    if problems:
        raise InvalidPayment("invalid features: " + ", ".join(problems))
    return features


def build_score_payload(row: dict) -> dict:
    return {
        "sender_account": str(row["SenderAccount"]).strip(),
        "timestamp": iso_utc(row["EventTime"]),
        "amount_paid": float(row["AmountPaid"]),
        "amount_received": float(row["AmountReceived"]),
        "payment_currency": str(row["PaymentCurrency"]).strip(),
        "receiving_currency": str(row["ReceivingCurrency"]).strip(),
        "from_bank": str(row["FromBank"]).strip(),
        "to_bank": str(row["ToBank"]).strip(),
        "payment_format": str(row["PaymentFormat"]).strip(),
        "features": parse_features(row.get("FeaturesJson")),
    }


def score_payment(api_url: str, payload: dict, token: str = "", timeout: float = 60.0) -> dict:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    http_request = request.Request(
        api_url.rstrip("/") + "/realtime/score",
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with request.urlopen(http_request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        if exc.code == 422:
            raise InvalidPayment(f"Fast Lane rejected the payment: {detail}") from None
        if exc.code in (401, 403):
            raise FastLaneUnavailable(f"Fast Lane authentication failed (HTTP {exc.code}): {detail}") from None
        raise FastLaneUnavailable(f"Fast Lane API returned HTTP {exc.code}: {detail}") from None
    except (error.URLError, TimeoutError, OSError) as exc:
        raise FastLaneUnavailable(f"Fast Lane API unavailable: {exc}") from None
    try:
        result = json.loads(body)
    except json.JSONDecodeError as exc:
        raise FastLaneUnavailable(f"Fast Lane API returned invalid JSON: {exc}") from None
    if not isinstance(result, dict) or result.get("decision") not in VALID_DECISIONS:
        raise FastLaneUnavailable(f"Fast Lane API returned an unexpected response: {body[:500]}")
    return result


def build_decision_row(payment: dict, result: dict, decision_time=None) -> dict:
    average = result.get("avg_amount_paid_30d")
    return {
        "EventId": str(payment["EventId"]),
        "EventTime": iso_utc(payment["EventTime"]),
        "DecisionTime": iso_utc(decision_time or datetime.now(timezone.utc)),
        "SenderAccount": str(payment["SenderAccount"]),
        "Decision": result["decision"],
        "XgbScore": float(result["xgb_score"]),
        "AvgAmountPaid30d": float(average) if average is not None else None,
        "HistoryCount30d": int(result["history_count_30d"]),
        "ReasonsJson": json.dumps(result.get("reasons", []), separators=(",", ":")),
    }


def build_ingest_command(rows: list[dict]) -> str:
    lines = "\n".join(json.dumps(row, allow_nan=False, separators=(",", ":")) for row in rows)
    return (
        '.ingest inline into table RealtimeDecisions '
        'with (format="json", ingestionMappingReference="RealtimeDecisionsJson") <|\n'
        + lines
    )


def pending_query(limit: int, run_date: date | None = None) -> str:
    date_filter = ""
    if run_date is not None:
        start = datetime(run_date.year, run_date.month, run_date.day, tzinfo=timezone.utc)
        end = start + timedelta(days=1)
        date_filter = (
            f"| where EventTime >= todatetime('{iso_utc(start)}') "
            f"and EventTime < todatetime('{iso_utc(end)}')\n"
        )
    return f"""let decided = RealtimeDecisions | distinct EventId;
UniqueCleanTransactions
{date_filter}| join kind=leftanti decided on EventId
| order by EventTime asc, EventId asc
| take {int(limit)}
| project EventId, EventTime, SenderAccount, ReceiverAccount, FromBank, ToBank,
          AmountPaid, AmountReceived, PaymentCurrency, ReceivingCurrency, PaymentFormat, FeaturesJson
"""


def fetch_pending(client, database: str, limit: int, run_date: date | None = None) -> list[dict]:
    from azure.kusto.data.exceptions import KustoError

    try:
        result = client.execute_query(database, pending_query(limit, run_date))
        table = result.primary_results[0]
        names = [column.column_name for column in table.columns]
        return [{name: row[name] for name in names} for row in table]
    except KustoError as exc:
        raise RuntimeError(f"Could not read pending payments from Eventhouse: {exc}") from None


def publish_decisions(client, database: str, rows: list[dict], chunk_size: int = 50) -> int:
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    from azure.kusto.data.exceptions import KustoError

    published = 0
    for index in range(0, len(rows), chunk_size):
        batch = rows[index:index + chunk_size]
        try:
            client.execute(database, build_ingest_command(batch))
        except KustoError as exc:
            raise RuntimeError(
                f"Publishing decisions to RealtimeDecisions failed after {published} row(s): {exc}"
            ) from None
        published += len(batch)
    return published


def kusto_client(endpoint: str):
    from azure.kusto.data import KustoClient, KustoConnectionStringBuilder

    return KustoClient(KustoConnectionStringBuilder.with_az_cli_authentication(endpoint))


def process_pending(client, database: str, api_url: str, token: str, limit: int,
                    run_date: date | None = None, chunk_size: int = 50) -> dict:
    rows = fetch_pending(client, database, limit, run_date)
    decisions = []
    skipped = []
    for row in rows:
        event_id = str(row.get("EventId"))
        try:
            payload = build_score_payload(row)
            result = score_payment(api_url, payload, token)
        except InvalidPayment as exc:
            skipped.append((event_id, str(exc)))
            continue
        decisions.append(build_decision_row(row, result))
    if decisions:
        publish_decisions(client, database, decisions, chunk_size)
    return {"pending": len(rows), "published": len(decisions), "skipped": skipped}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", type=date.fromisoformat, default=None,
                        help="Only score payments whose EventTime falls on this UTC day (YYYY-MM-DD)")
    parser.add_argument("--limit", type=int, default=100, help="Maximum payments to process per run/poll")
    parser.add_argument("--chunk-size", type=int, default=50, help="Decision rows per Eventhouse ingest command")
    parser.add_argument("--api-url", default=os.environ.get("FINDETECT_REALTIME_API_URL", "http://127.0.0.1:8001"))
    parser.add_argument("--dry-run", action="store_true", help="List pending payments from Eventhouse without scoring")
    parser.add_argument("--watch", action="store_true", help="Keep polling for new payments until interrupted")
    parser.add_argument("--interval", type=float, default=15.0, help="Seconds between polls in --watch mode")
    args = parser.parse_args()
    if args.limit < 1 or args.chunk_size < 1 or not isfinite(args.interval) or args.interval < 0:
        parser.error("Use positive --limit/--chunk-size and a finite nonnegative --interval")

    endpoint = os.environ.get("FINDETECT_KUSTO_QUERY_ENDPOINT", "").strip()
    if not endpoint:
        parser.error("Set FINDETECT_KUSTO_QUERY_ENDPOINT to the database Query URI")
    database = os.environ.get("FINDETECT_KUSTO_DATABASE", "FindetectRealtimeDB").strip()
    token = os.environ.get("FINDETECT_API_TOKEN", "").strip()

    try:
        client = kusto_client(endpoint)
    except Exception as exc:
        parser.exit(1, f"Could not create the Eventhouse client: {exc}\n")
    try:
        while True:
            if args.dry_run:
                rows = fetch_pending(client, database, args.limit, args.date)
                print(f"Pending payments: {len(rows)}")
                for row in rows[:10]:
                    print(f"  {row['EventId']}  {iso_utc(row['EventTime'])}  sender={row['SenderAccount']}")
                return
            try:
                stats = process_pending(
                    client, database, args.api_url, token, args.limit, args.date, args.chunk_size,
                )
            except (InvalidPayment, FastLaneUnavailable, RuntimeError) as exc:
                parser.exit(1, f"{exc}\n")
            print(
                f"Pending: {stats['pending']} | Published: {stats['published']} | "
                f"Skipped: {len(stats['skipped'])}"
            )
            for event_id, reason in stats["skipped"][:10]:
                print(f"  skipped {event_id}: {reason}", file=sys.stderr)
            if not args.watch:
                return
            if not stats["pending"]:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        client.close()


if __name__ == "__main__":
    main()

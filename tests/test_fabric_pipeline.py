from datetime import date, datetime, timezone
import json
from urllib import error

import duckdb
import pandas as pd
import pytest

from src.batch.silver_input import FEATURE_COLUMNS, build_silver_batch_parquet, reader_sql
from src.realtime import decision_writer as writer
from src.realtime.features import XGB_FEATURES


def _silver_row(event_id, event_time, features, **overrides):
    row = {
        "EventId": event_id,
        "EventTime": event_time,
        "SenderAccount": "SENDER-1",
        "ReceiverAccount": "RECEIVER-1",
        "FromBank": "10",
        "ToBank": "10",
        "AmountPaid": 125.5,
        "AmountReceived": 125.5,
        "PaymentCurrency": "USD",
        "ReceivingCurrency": "USD",
        "PaymentFormat": "Wire",
        "FeaturesJson": json.dumps(features),
    }
    row.update(overrides)
    return row


def test_silver_input_dedupes_by_event_id_and_expands_features(tmp_path):
    features = {name: float(index + 1) for index, name in enumerate(FEATURE_COLUMNS)}
    rows = [
        # Later duplicate of PAY-1 must lose to the earlier replay row.
        _silver_row("PAY-1", "2022-10-23T23:30:00Z",
                    {**features, "sender_out_degree": 99.0}, PaymentFormat="Wire"),
        _silver_row("PAY-1", "2022-10-23T23:05:00Z",
                    {**features, "unexpected_key": 1.0},
                    PaymentFormat="Wire", ReceivingCurrency="EUR", ToBank="20"),
        _silver_row("PAY-2", "2022-10-23T01:00:00Z", features, FromBank="7", ToBank="7"),
        _silver_row("PAY-3", "2022-10-24T00:10:00Z", features),
        _silver_row("", "2022-10-23T02:00:00Z", features),
    ]
    input_path = tmp_path / "clean_transactions.parquet"
    output_path = tmp_path / "silver_batch.parquet"
    pd.DataFrame(rows).to_parquet(input_path, index=False)

    stats = build_silver_batch_parquet(input_path, output_path, run_date="2022-10-23")

    assert stats["input_rows"] == 5
    assert stats["blank_event_ids"] == 1
    assert stats["duplicates_removed"] == 1
    assert stats["rows"] == 2

    con = duckdb.connect()
    try:
        result = con.execute(
            "SELECT * FROM read_parquet(?) ORDER BY \"EventId\"",
            [output_path.as_posix()],
        ).df()
    finally:
        con.close()

    assert list(result["EventId"]) == ["PAY-1", "PAY-2"]
    assert result["Timestamp"].iloc[0] == pd.Timestamp("2022-10-23 23:05:00")
    assert result["Account"].iloc[0] == "SENDER-1"
    assert result["Account_duplicated_0"].iloc[0] == "RECEIVER-1"
    assert result["From Bank"].iloc[0] == "10"
    assert result["Amount Paid"].iloc[0] == 125.5
    assert result["Payment Currency"].iloc[0] == "USD"
    assert result["Receiving Currency"].iloc[0] == "EUR"
    assert result["Payment Format"].iloc[0] == "Wire"

    for name in FEATURE_COLUMNS:
        assert name in result.columns
        assert result[name].iloc[0] == pytest.approx(features[name])
    assert result["hour_of_day"].iloc[0] == pytest.approx(23.0)
    assert result["currency_mismatch"].iloc[0] == pytest.approx(1.0)
    assert result["same_bank"].iloc[0] == pytest.approx(0.0)
    assert result["same_bank"].iloc[1] == pytest.approx(1.0)
    assert result["payment_format_hash"].iloc[0] == pytest.approx(5.0)

    assert "unexpected_key" not in result.columns
    assert "FeaturesJson" not in result.columns


def test_silver_input_reads_exported_csv_folder(tmp_path):
    features = {name: 1.0 for name in FEATURE_COLUMNS}
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    pd.DataFrame([
        _silver_row("CSV-1", "2022-10-23T10:00:00Z", features),
        _silver_row("CSV-1", "2022-10-23T10:05:00Z", features),
    ]).to_csv(export_dir / "part-00000.csv", index=False)

    assert reader_sql(export_dir).startswith("read_csv_auto(")
    output_path = tmp_path / "out.parquet"
    stats = build_silver_batch_parquet(export_dir, output_path)
    assert stats["duplicates_removed"] == 1
    assert stats["rows"] == 1


def _payment_row():
    features = {name: float(index) / 10 for index, name in enumerate(writer.API_FEATURES)}
    return _silver_row(
        "EVENT-1", datetime(2022, 10, 23, 23, 30, tzinfo=timezone.utc),
        {**features, "unexpected_key": 1.0, "Amount Paid": 999.0},
        SenderAccount="sender-1", AmountPaid=9600.0, AmountReceived=9600.0,
    )


def _score_result():
    return {
        "decision": "FLAG",
        "xgb_score": 0.73,
        "avg_amount_paid_30d": None,
        "history_count_30d": 0,
        "outgoing_transfers_previous_60s": 4,
        "reasons": ["FIVE_OUTGOING_TRANSFERS_IN_60_SECONDS"],
    }


def test_decision_writer_builds_payload_and_decision_mapping_rows():
    row = _payment_row()
    payload = writer.build_score_payload(row)

    assert payload["sender_account"] == "sender-1"
    assert payload["timestamp"] == "2022-10-23T23:30:00Z"
    assert payload["amount_paid"] == 9600.0
    assert set(payload["features"]) == set(writer.API_FEATURES)
    assert "unexpected_key" not in payload["features"]
    assert len(writer.API_FEATURES) == len(set(XGB_FEATURES) - writer.DERIVED) == 28

    decision = writer.build_decision_row(
        row, _score_result(), decision_time=datetime(2022, 10, 24, 1, 2, 3, tzinfo=timezone.utc),
    )
    assert list(decision) == [
        "EventId", "EventTime", "DecisionTime", "SenderAccount", "Decision", "XgbScore",
        "AvgAmountPaid30d", "HistoryCount30d", "ReasonsJson",
    ]
    assert decision["EventId"] == "EVENT-1"
    assert decision["EventTime"] == "2022-10-23T23:30:00Z"
    assert decision["DecisionTime"] == "2022-10-24T01:02:03Z"
    assert decision["Decision"] == "FLAG"
    assert decision["XgbScore"] == pytest.approx(0.73)
    assert decision["AvgAmountPaid30d"] is None
    assert decision["HistoryCount30d"] == 0
    assert json.loads(decision["ReasonsJson"]) == ["FIVE_OUTGOING_TRANSFERS_IN_60_SECONDS"]

    command = writer.build_ingest_command([decision])
    header, body = command.split("\n", 1)
    assert ".ingest inline into table RealtimeDecisions" in header
    assert 'format="json"' in header
    assert 'ingestionMappingReference="RealtimeDecisionsJson"' in header
    assert json.loads(body) == decision


def test_decision_writer_rejects_incomplete_or_invalid_features():
    row = _payment_row()
    features = json.loads(row["FeaturesJson"])
    features.pop("sender_out_degree")
    with pytest.raises(writer.InvalidPayment, match="sender_out_degree"):
        writer.build_score_payload({**row, "FeaturesJson": json.dumps(features)})
    with pytest.raises(writer.InvalidPayment, match="not valid JSON"):
        writer.build_score_payload({**row, "FeaturesJson": "{broken"})
    with pytest.raises(writer.InvalidPayment, match="not finite"):
        writer.build_score_payload({
            **row,
            "FeaturesJson": json.dumps({**json.loads(row["FeaturesJson"]), "sender_out_degree": float("nan")}),
        })


def test_decision_writer_pending_query_is_deduplicated_and_date_bounded():
    query = writer.pending_query(25, date(2022, 10, 23))
    assert "UniqueCleanTransactions" in query
    assert "join kind=leftanti" in query
    assert "RealtimeDecisions" in query
    assert "take 25" in query
    assert "2022-10-23T00:00:00Z" in query
    assert "2022-10-24T00:00:00Z" in query
    assert "todatetime" not in writer.pending_query(10)


def test_decision_writer_processes_valid_rows_and_skips_invalid(monkeypatch):
    good = _payment_row()
    bad_features = {name: 1.0 for name in writer.API_FEATURES if name != "sender_out_degree"}
    bad = _silver_row("EVENT-2", "2022-10-23T23:31:00Z", {**bad_features, "unused": 1.0})
    published = []

    monkeypatch.setattr(writer, "fetch_pending", lambda client, db, limit, day: [good, bad])
    monkeypatch.setattr(writer, "score_payment", lambda url, payload, token: _score_result())
    monkeypatch.setattr(writer, "publish_decisions", lambda client, db, rows, size: published.extend(rows) or len(rows))

    stats = writer.process_pending(object(), "FindetectRealtimeDB", "http://api", "", 100)

    assert stats["pending"] == 2
    assert stats["published"] == 1
    assert len(published) == 1
    assert published[0]["EventId"] == "EVENT-1"
    assert stats["skipped"][0][0] == "EVENT-2"
    assert "sender_out_degree" in stats["skipped"][0][1]


def test_score_payment_maps_http_errors(monkeypatch):
    class FakeResponse:
        def __init__(self, body):
            self.body = json.dumps(body).encode()

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(http_request, timeout):
        return FakeResponse(_score_result())

    monkeypatch.setattr(writer.request, "urlopen", fake_urlopen)
    assert writer.score_payment("http://api", {"sender_account": "s"})["decision"] == "FLAG"

    class FakeHTTPError(error.HTTPError):

        def read(self, *args, **kwargs):
            return b'{"detail":"missing features"}'

    def reject_422(http_request, timeout):
        raise FakeHTTPError("http://api/realtime/score", 422, "Unprocessable", {}, None)

    monkeypatch.setattr(writer.request, "urlopen", reject_422)
    with pytest.raises(writer.InvalidPayment, match="rejected the payment"):
        writer.score_payment("http://api", {"sender_account": "s"})

    def reject_503(http_request, timeout):
        raise FakeHTTPError("http://api/realtime/score", 503, "Unavailable", {}, None)

    monkeypatch.setattr(writer.request, "urlopen", reject_503)
    with pytest.raises(writer.FastLaneUnavailable, match="503"):
        writer.score_payment("http://api", {"sender_account": "s"})

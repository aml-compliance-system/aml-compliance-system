from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3

import pandas as pd
from fastapi.testclient import TestClient

from src import config
from src.batch.graph_patterns import add_graph_patterns
from src.realtime.api import app
from src.realtime.history import SCHEMA
from src.realtime.xgb_model import XGB_FEATURES


def test_live_route_uses_past_same_currency_sender_history(monkeypatch, tmp_path):
    now = datetime(2025, 1, 31, 12, tzinfo=timezone.utc)
    path = tmp_path / "history.db"
    monkeypatch.setattr(config, "REALTIME_HISTORY_DB", path)
    monkeypatch.setattr(config, "API_TOKEN", "")
    monkeypatch.setattr(config, "REALTIME_STOP_SCORE", 1.0)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        rows = [
            ("sender", "USD", now - timedelta(minutes=5), 9_500),
            ("sender", "USD", now - timedelta(minutes=30), 9_700),
            ("sender", "USD", now - timedelta(days=29), 800),
            ("sender", "USD", now - timedelta(days=31), 50),
            ("sender", "USD", now, 50),
            ("sender", "USD", now + timedelta(seconds=1), 50),
            ("sender", "GBP", now - timedelta(minutes=5), 50),
            ("another", "USD", now - timedelta(minutes=5), 50),
        ]
        db.executemany("INSERT INTO spending VALUES (?, ?, ?, ?)", [
            (sender, currency, round(timestamp.timestamp() * 1_000_000), amount)
            for sender, currency, timestamp, amount in rows
        ])

    generated = {"Amount Paid", "Amount Received", "hour_of_day", "currency_mismatch", "same_bank", "payment_format_hash"}
    payload = {
        "sender_account": "sender", "timestamp": now.isoformat(), "amount_paid": 9_600,
        "amount_received": 9_600, "payment_currency": "US Dollar", "receiving_currency": "US Dollar",
        "from_bank": "1", "to_bank": "2", "payment_format": "Wire",
        "features": {name: 0.0 for name in XGB_FEATURES if name not in generated},
    }
    with TestClient(app) as client:
        response = client.post("/realtime/score", json=payload)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["decision"] == "FLAG"
        assert result["avg_amount_paid_30d"] == (9_500 + 9_700 + 800) / 3
        assert result["history_count_30d"] == 3
        assert "RAPID_NEAR_LIMIT_USD_TRANSFERS" in result["reasons"]
        monkeypatch.setattr(config, "REALTIME_STOP_SCORE", result["xgb_score"])
        assert client.post("/realtime/score", json=payload).json()["decision"] == "STOP"
        monkeypatch.setattr(config, "REALTIME_STOP_SCORE", 1.0)
        monkeypatch.setattr(config, "REALTIME_FLAG_SCORE", 1.0)
        payload["sender_account"] = "new_sender"
        assert client.post("/realtime/score", json=payload).json()["decision"] == "CONTINUE"
        with closing(sqlite3.connect(path)) as db, db:
            db.executemany("INSERT INTO spending VALUES (?, ?, ?, ?)", [
                ("velocity", "GBP", round((now - timedelta(seconds=seconds)).timestamp() * 1_000_000), 10)
                for seconds in (0, 1, 20, 40, 60)
            ])
        payload["sender_account"] = "velocity"
        result = client.post("/realtime/score", json=payload).json()
        assert result["outgoing_transfers_previous_60s"] == 3
        assert result["decision"] == "CONTINUE"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("INSERT INTO spending VALUES (?, ?, ?, ?)", (
                "velocity", "EUR", round((now - timedelta(seconds=59)).timestamp() * 1_000_000), 10,
            ))
        result = client.post("/realtime/score", json=payload).json()
        assert result["outgoing_transfers_previous_60s"] == 4
        assert result["decision"] == "FLAG"
        assert "FIVE_OUTGOING_TRANSFERS_IN_60_SECONDS" in result["reasons"]
        payload["features"].pop("sender_out_degree")
        assert client.post("/realtime/score", json=payload).status_code == 422


def test_graph_patterns_find_a_directed_ring_and_currency_matched_pass_through():
    day = pd.Timestamp("2025-01-31")
    accounts = pd.DataFrame({"graph_date": day, "Account": ["A", "B", "C", "D"], "fan_score": 0.0})
    edges = pd.DataFrame([
        (day, "A", "B", 100.0, "USD", day + pd.Timedelta(minutes=1)),
        (day, "B", "C", 105.0, "USD", day + pd.Timedelta(minutes=2)),
        (day, "C", "A", 100.0, "EUR", day + pd.Timedelta(minutes=3)),
        (day, "A", "D", 100.0, "USD", day + pd.Timedelta(minutes=4)),
    ], columns=["graph_date", "sender", "receiver", "amount", "currency", "timestamp"])
    features = add_graph_patterns(accounts, edges).set_index("Account")
    assert features["cycle_involvement"].to_dict() == {"A": 1.0, "B": 1.0, "C": 1.0, "D": 0.0}
    assert features["pass_through_score"].to_dict() == {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0}


def test_batch_pipeline_runs_graph_and_models_in_one_step(monkeypatch):
    from src.batch import LangGraph

    def learn(state):
        assert state["ml_probabilities"] == {"xgb": [0.1], "anomaly": [0.2], "behavioral": [0.3]}
        assert state["subgraph_data"] == {"graph_context_ready": True}
        return {"risk_scores": pd.DataFrame({"risk": [0.5]})}

    monkeypatch.setattr(LangGraph, "preprocessing_node", lambda _: {"final_df": pd.DataFrame()})
    monkeypatch.setattr(LangGraph, "customer_deviation_node", lambda _: {"history_parquet_path": "history.parquet"})
    monkeypatch.setattr(LangGraph, "run_xgboost_model", lambda _: {"ml_probabilities": {"xgb": [0.1]}})
    monkeypatch.setattr(LangGraph, "run_anomaly_model", lambda _: {"ml_probabilities": {"anomaly": [0.2]}})
    monkeypatch.setattr(LangGraph, "run_behavioral_model", lambda _: {"ml_probabilities": {"behavioral": [0.3]}})
    monkeypatch.setattr(LangGraph, "graph_context_node", lambda _: {"subgraph_data": {"graph_context_ready": True}})
    monkeypatch.setattr(LangGraph, "meta_learner_node", learn)
    monkeypatch.setattr(LangGraph, "risk_agent_node", lambda _: {"final_insights": [{"Account": "A"}]})
    monkeypatch.setattr(LangGraph, "llm_api_node", lambda _: {"sar_reports": ["draft"]})
    monkeypatch.setattr(LangGraph, "evaluation_node", lambda _: {"evaluation_metrics": {"completed": True}})

    states = list(LangGraph.build_aml_pipeline().stream(
        {"final_parquet_path": "input.parquet"}, stream_mode="values",
    ))
    previous_fields = set()
    new_fields = []
    for state in states:
        fields = set(state)
        if not state.get("ml_probabilities"):
            fields.discard("ml_probabilities")
        new_fields.append(fields - previous_fields)
        previous_fields = fields

    assert new_fields == [
        {"final_parquet_path"},
        {"final_df"},
        {"history_parquet_path"},
        {"ml_probabilities", "subgraph_data"},
        {"risk_scores"},
        {"final_insights"},
        {"sar_reports"},
        {"evaluation_metrics"},
    ]

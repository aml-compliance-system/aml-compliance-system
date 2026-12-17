"""Run with uvicorn src.realtime.api:app."""
from contextlib import asynccontextmanager
from datetime import timezone
from functools import partial
from math import isfinite
import os
import secrets
import sqlite3
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat

from src import config
from .history import NEAR_USD_LIMIT, USD_LIMIT, currency_code, sender_history
from .fabric_history import FabricHistory, FabricHistoryUnavailable
from .features import PAYMENT_FORMAT_CODES, XGB_FEATURES
from .xgb_model import load_booster
from .rules import additional_rule_reasons


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sender_account: str = Field(min_length=1, max_length=128)
    timestamp: AwareDatetime
    amount_paid: FiniteFloat = Field(ge=0, le=1e30)
    amount_received: FiniteFloat = Field(ge=0, le=1e30)
    payment_currency: str = Field(min_length=1, max_length=32)
    receiving_currency: str = Field(min_length=1, max_length=32)
    from_bank: str = Field(min_length=1, max_length=128)
    to_bank: str = Field(min_length=1, max_length=128)
    payment_format: str = Field(min_length=1, max_length=64)
    # Point-in-time numerical features supplied by the payment/feature service.
    features: dict[str, FiniteFloat]


class Decision(BaseModel):
    decision: Literal["STOP", "FLAG", "CONTINUE"]
    xgb_score: float
    avg_amount_paid_30d: float | None
    history_count_30d: int
    outgoing_transfers_previous_60s: int | None = None
    reasons: list[str]


def require_token(authorization: str | None = Header(default=None)):
    if config.API_TOKEN and not secrets.compare_digest(
        (authorization or "").encode(), f"Bearer {config.API_TOKEN}".encode()
    ):
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not 0 <= config.REALTIME_FLAG_SCORE < config.REALTIME_STOP_SCORE <= 1:
        raise ValueError("Real-time thresholds must satisfy 0 <= FLAG < STOP <= 1")
    app.state.booster = load_booster(nthread=1)
    endpoint = os.environ.get("FINDETECT_KUSTO_QUERY_ENDPOINT", "").strip()
    if endpoint:
        database = os.environ.get("FINDETECT_KUSTO_DATABASE", "FindetectRealtimeDB")
        history = FabricHistory(endpoint, database)
        app.state.sender_history = history
        try:
            yield
        finally:
            history.close()
    else:
        app.state.sender_history = partial(sender_history, config.REALTIME_HISTORY_DB)
        yield


app = FastAPI(title="FINDETECT Real-Time Payment Screening", lifespan=lifespan)


@app.post("/realtime/score", response_model=Decision, dependencies=[Depends(require_token)])
def score_payment(payment: Payment, request: Request):
    currency = currency_code(payment.payment_currency)
    values = {
        "Amount Paid": payment.amount_paid,
        "Amount Received": payment.amount_received,
        "hour_of_day": payment.timestamp.astimezone(timezone.utc).hour,
        "currency_mismatch": float(payment.payment_currency != payment.receiving_currency),
        "same_bank": float(payment.from_bank == payment.to_bank),
        "payment_format_hash": PAYMENT_FORMAT_CODES.get(payment.payment_format, -1),
    }
    expected = set(XGB_FEATURES) - values.keys()
    missing = expected - payment.features.keys()
    unexpected = payment.features.keys() - expected
    if missing or unexpected:
        raise HTTPException(422, {"missing_features": sorted(missing), "unexpected_features": sorted(unexpected)})
    if any(abs(value) > 1e30 for value in payment.features.values()):
        raise HTTPException(422, "Numerical features exceed the supported range")
    values.update(payment.features)

    try:
        average, count, rapid_count, previous_minute = request.app.state.sender_history(
            payment.sender_account, currency, payment.timestamp
        )
    except (sqlite3.Error, FabricHistoryUnavailable) as exc:
        raise HTTPException(503, "Sender spending history is unavailable") from exc

    inputs = np.asarray([[values[name] for name in XGB_FEATURES]], dtype=np.float32)
    score = float(request.app.state.booster.inplace_predict(inputs)[0])
    if not isfinite(score) or not 0 <= score <= 1:
        raise HTTPException(503, "Model score is unavailable")

    reasons = []
    if previous_minute is not None and previous_minute >= 4:
        reasons.append("FIVE_OUTGOING_TRANSFERS_IN_60_SECONDS")
    if currency == "USD" and NEAR_USD_LIMIT <= payment.amount_paid < USD_LIMIT and rapid_count >= 2:
        reasons.append("RAPID_NEAR_LIMIT_USD_TRANSFERS")
    if count >= 3 and average > 0 and payment.amount_paid >= 5 * average:
        reasons.append("AMOUNT_ABOVE_SENDER_BASELINE")

    reasons.extend(additional_rule_reasons(payment.features, payment.amount_paid, average, count))

    decision = "CONTINUE"
    if score >= config.REALTIME_STOP_SCORE:
        decision = "STOP"
        reasons.append("XGBOOST_STOP_THRESHOLD")
    else:
        if score >= config.REALTIME_FLAG_SCORE:
            reasons.append("XGBOOST_FLAG_THRESHOLD")
        if reasons:
            decision = "FLAG"

    return Decision(
        decision=decision, xgb_score=score, avg_amount_paid_30d=average,
        history_count_30d=count, outgoing_transfers_previous_60s=previous_minute,
        reasons=reasons,
    )

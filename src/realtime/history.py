"""Indexed sender spending history shared by the API and the Lakehouse refresh."""
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

LOOKBACK = timedelta(days=30)
RAPID_WINDOW = timedelta(hours=1)
NEAR_USD_LIMIT = 9_000
USD_LIMIT = 10_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS spending (
    sender TEXT NOT NULL,
    currency TEXT NOT NULL,
    occurred_at_us INTEGER NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0)
);
CREATE INDEX IF NOT EXISTS sender_spending
ON spending (sender, currency, occurred_at_us, amount);
"""


def currency_code(currency: str) -> str:
    normalized = currency.strip().upper()
    return "USD" if normalized == "US DOLLAR" else normalized


def sender_history(path: Path, sender: str, currency: str, timestamp):
    """Return spending history and velocity strictly before the payment."""
    end = round(timestamp.timestamp() * 1_000_000)
    start = end - LOOKBACK // timedelta(microseconds=1)
    recent = end - RAPID_WINDOW // timedelta(microseconds=1)
    minute_start = end - 60_000_000
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.5)) as db:
        return db.execute(
            """
            SELECT AVG(amount), COUNT(*),
                   COUNT(CASE WHEN occurred_at_us >= ? AND amount >= ? AND amount < ? THEN 1 END),
                   (SELECT COUNT(*) FROM spending
                    WHERE sender = ? AND occurred_at_us > ? AND occurred_at_us < ?)
            FROM spending
            WHERE sender = ? AND currency = ? AND occurred_at_us >= ? AND occurred_at_us < ?
            """,
            (recent, NEAR_USD_LIMIT, USD_LIMIT, sender, minute_start, end, sender, currency, start, end),
        ).fetchone()

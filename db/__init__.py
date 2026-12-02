"""DuckDB connection helpers."""
from __future__ import annotations

import os
from pathlib import Path

import duckdb

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
DEFAULT_DB = os.environ.get("TRAIN_DB_PATH", str(Path(__file__).resolve().parent.parent / "data" / "trains.duckdb"))


def connect(path: str | None = None) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB database (":memory:" allowed) and ensure the schema exists."""
    path = path or DEFAULT_DB
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(path)
    con.execute(SCHEMA_PATH.read_text())
    return con


UPSERT_OBSERVATION = """
INSERT INTO observations
    (train_no, run_date, station_code, seq, sched_arr, actual_arr, delay_min, observed_at, source)
SELECT * FROM _incoming
ON CONFLICT (train_no, run_date, station_code) DO UPDATE SET
    seq = excluded.seq,
    sched_arr = excluded.sched_arr,
    actual_arr = excluded.actual_arr,
    delay_min = excluded.delay_min,
    observed_at = excluded.observed_at,
    source = excluded.source
"""


def upsert_observations(con: duckdb.DuckDBPyConnection, rows: list[tuple]) -> None:
    if not rows:
        return
    import pandas as pd

    cols = ["train_no", "run_date", "station_code", "seq", "sched_arr",
            "actual_arr", "delay_min", "observed_at", "source"]
    df = pd.DataFrame(rows, columns=cols).astype({"delay_min": "Int64"})
    # One row per key in a single batch; the last one wins, like a later poll.
    df = df.drop_duplicates(["train_no", "run_date", "station_code"], keep="last")
    con.register("_incoming", df)
    try:
        con.execute(UPSERT_OBSERVATION)
    finally:
        con.unregister("_incoming")


def one(con: duckdb.DuckDBPyConnection, sql: str, params=None):
    """First row or None. Reads the whole result so the connection is free for the next query
    (DuckDB 2.x refuses new work while a result is only partly fetched)."""
    rows = con.execute(sql, params or []).fetchall()
    return rows[0] if rows else None

"""DuckDB connection helpers."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import duckdb

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class DataMixError(RuntimeError):
    """Refused to put synthetic and real data in the same database."""


def connect(path: str | None = None, wait_s: float = 10.0) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB database (":memory:" allowed) and ensure the schema exists.

    DuckDB lets only one process hold the file at a time, so the UI and the
    poller each open short-lived connections. If the file is locked by the
    other process, retry for up to `wait_s` seconds.
    """
    if path is None:
        import config
        path = config.db_path()
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_s
    while True:
        try:
            con = duckdb.connect(path)
            break
        except duckdb.IOException as e:
            if "lock" not in str(e).lower() or time.monotonic() > deadline:
                raise
            time.sleep(0.25)
    con.execute(SCHEMA_PATH.read_text())
    # Migration: sched_arr became nullable (historical data may lack timetable times).
    nn = con.execute("""SELECT is_nullable FROM information_schema.columns
                        WHERE table_name='observations' AND column_name='sched_arr'""").fetchall()
    if nn and nn[0][0] == "NO":
        con.execute("ALTER TABLE observations ALTER COLUMN sched_arr DROP NOT NULL")
    return con


@contextmanager
def session(path: str | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Short-lived connection, closed on exit so other processes can get the lock."""
    con = connect(path)
    try:
        yield con
    finally:
        con.close()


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


def check_kind(con: duckdb.DuckDBPyConnection, synthetic: bool) -> None:
    """Raise DataMixError if the database already holds the other kind of data.

    A database is either all synthetic (demo) or all real (live), never both,
    so stats can never average real and made-up delays together.
    """
    rows = con.execute("SELECT DISTINCT source = 'synthetic' FROM trains").fetchall()
    kinds = {r[0] for r in rows}
    if kinds and kinds != {synthetic}:
        have, want = ("synthetic", "real") if synthetic is False else ("real", "synthetic")
        raise DataMixError(
            f"This database holds {have} data; refusing to add {want} data. "
            "Use DATA_MODE=demo for synthetic data and DATA_MODE=live for real data.")

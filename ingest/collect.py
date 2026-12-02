"""Scheduled poller: fetch live status and append/update station-level observations.

    python -m ingest.collect --once                 # one pass over all trains
    python -m ingest.collect --interval 600         # every 10 minutes
    python -m ingest.collect --trains 12951 12301   # only these trains

Each reached station becomes one observation row keyed on
(train_no, run_date, station_code); later polls update the row.
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import date, datetime

import duckdb

from db import check_kind, one, session, upsert_observations
from ingest.provider import LiveStatus, LiveStatusProvider

log = logging.getLogger("collect")


def rows_from_status(s: LiveStatus) -> list[tuple]:
    run_date = date.fromisoformat(s.run_date)
    source = s.source + (" (synthetic)" if s.synthetic and s.source != "synthetic" else "")
    return [
        (s.train_no, run_date, st.station_code, st.seq, st.sched_arr, st.actual_arr,
         st.delay_min, s.fetched_at, source)
        for st in s.stations if st.actual_arr is not None
    ]


def _ensure_train(con: duckdb.DuckDBPyConnection, s: LiveStatus, name: str | None) -> None:
    if one(con, "SELECT 1 FROM trains WHERE train_no = ?", [s.train_no]):
        return
    codes = [st.station_code for st in s.stations]
    con.execute("INSERT INTO trains VALUES (?, ?, ?, ?, ?)",
                [s.train_no, name or s.train_no, codes[0], codes[-1],
                 "synthetic" if s.synthetic else s.source])
    for c in codes:
        con.execute("INSERT OR IGNORE INTO stations VALUES (?, ?)", [c, c])


def fetch_statuses(provider: LiveStatusProvider, train_nos: list[str]
                   ) -> dict[str, tuple[LiveStatus, str | None] | str]:
    """Call the provider for each train (no database access). Never raises per train."""
    out: dict[str, tuple[LiveStatus, str | None] | str] = {}
    for no in train_nos:
        try:
            s = provider.get_status(no)
            out[no] = (s, getattr(provider, "last_meta", {}).get("train_name"))
        except Exception as e:
            log.warning("poll %s failed: %s", no, e)
            out[no] = f"error: {e}"
    return out


def store_statuses(con: duckdb.DuckDBPyConnection, fetched: dict) -> dict[str, int | str]:
    out: dict[str, int | str] = {}
    for no, v in fetched.items():
        if isinstance(v, str):
            out[no] = v
            continue
        s, name = v
        if not s.stations:  # run not started yet: nothing to store
            out[no] = 0
            continue
        try:
            check_kind(con, synthetic=s.synthetic)
            _ensure_train(con, s, name)
            rows = rows_from_status(s)
            upsert_observations(con, rows)
            out[no] = len(rows)
        except Exception as e:
            log.warning("store %s failed: %s", no, e)
            out[no] = f"error: {e}"
    return out


def all_train_nos(con: duckdb.DuckDBPyConnection) -> list[str]:
    return [r[0] for r in con.execute("SELECT train_no FROM trains ORDER BY train_no").fetchall()]


def poll_once(con: duckdb.DuckDBPyConnection, provider: LiveStatusProvider,
              train_nos: list[str] | None = None) -> dict[str, int | str]:
    """Poll each train once. Returns {train_no: rows written | 'error: ...'}; never raises per train."""
    return store_statuses(con, fetch_statuses(provider, train_nos or all_train_nos(con)))


def main() -> None:
    from dotenv import load_dotenv

    import config

    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None)
    ap.add_argument("--trains", nargs="*", help="train numbers (default: all in DB)")
    ap.add_argument("--interval", type=int, default=600, help="seconds between polls")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    provider = config.provider()
    log.info("mode: %s, provider: %s, db: %s", config.mode(), provider.name, args.db or config.db_path())
    while True:
        # Hold the database only for reads/writes, never during API calls,
        # so the UI can use it between them.
        train_nos = args.trains
        if not train_nos:
            with session(args.db) as con:
                train_nos = all_train_nos(con)
            if not train_nos:
                raise SystemExit("No trains in the database yet. Pass --trains 12951 ... to start tracking some.")
        fetched = fetch_statuses(provider, train_nos)
        with session(args.db) as con:
            res = store_statuses(con, fetched)
        ok = sum(v for v in res.values() if isinstance(v, int))
        errs = sum(1 for v in res.values() if isinstance(v, str))
        log.info("%s: %d rows written, %d trains failed", datetime.now().isoformat(timespec="seconds"), ok, errs)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()

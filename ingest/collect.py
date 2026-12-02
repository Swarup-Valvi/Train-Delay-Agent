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

from db import one, connect, upsert_observations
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


def poll_once(con: duckdb.DuckDBPyConnection, provider: LiveStatusProvider,
              train_nos: list[str] | None = None) -> dict[str, int | str]:
    """Poll each train once. Returns {train_no: rows written | 'error: ...'}; never raises per train."""
    if train_nos is None:
        train_nos = [r[0] for r in con.execute("SELECT train_no FROM trains ORDER BY train_no").fetchall()]
    out: dict[str, int | str] = {}
    for no in train_nos:
        try:
            s = provider.get_status(no)
            _ensure_train(con, s, getattr(provider, "last_meta", {}).get("train_name"))
            rows = rows_from_status(s)
            upsert_observations(con, rows)
            out[no] = len(rows)
        except Exception as e:
            log.warning("poll %s failed: %s", no, e)
            out[no] = f"error: {e}"
    return out


def main() -> None:
    from dotenv import load_dotenv

    from ingest.rapidapi import get_provider

    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None)
    ap.add_argument("--trains", nargs="*", help="train numbers (default: all in DB)")
    ap.add_argument("--interval", type=int, default=600, help="seconds between polls")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    con = connect(args.db)
    provider = get_provider()
    log.info("provider: %s", provider.name)
    while True:
        res = poll_once(con, provider, args.trains)
        ok = sum(v for v in res.values() if isinstance(v, int))
        errs = sum(1 for v in res.values() if isinstance(v, str))
        log.info("%s: %d rows written, %d trains failed", datetime.now().isoformat(timespec="seconds"), ok, errs)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()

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
import threading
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


def _ensure_train(con: duckdb.DuckDBPyConnection, s: LiveStatus, meta: dict) -> bool:
    """Add the train if new. Returns False if its route endpoints are unknown."""
    if one(con, "SELECT 1 FROM trains WHERE train_no = ?", [s.train_no]):
        return True
    codes = [st.station_code for st in s.stations]
    origin = codes[0] if codes else meta.get("origin")
    dest = codes[-1] if codes else meta.get("destination")
    if not origin or not dest:
        return False
    con.execute("INSERT INTO trains VALUES (?, ?, ?, ?, ?)",
                [s.train_no, meta.get("train_name") or s.train_no, origin, dest,
                 "synthetic" if s.synthetic else s.source])
    for c in {*codes, origin, dest}:
        con.execute("INSERT OR IGNORE INTO stations VALUES (?, ?)", [c, c])
    return True


def fetch_statuses(provider: LiveStatusProvider, train_nos: list[str]
                   ) -> dict[str, tuple[LiveStatus, dict] | str]:
    """Call the provider for each train (no database access). Never raises per train."""
    out: dict[str, tuple[LiveStatus, dict] | str] = {}
    for no in train_nos:
        try:
            s = provider.get_status(no)
            out[no] = (s, dict(getattr(provider, "last_meta", {}) or {}))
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
        s, meta = v
        try:
            check_kind(con, synthetic=s.synthetic)
            if not _ensure_train(con, s, meta) or not s.stations:
                out[no] = 0  # e.g. run not started yet: nothing to store
                continue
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


def poll_db(db_path: str, provider: LiveStatusProvider,
            train_nos: list[str] | None = None) -> dict[str, int | str]:
    """Poll using short-lived connections: the database is held only for reads and
    writes, never during API calls, so the UI and this poller can share it."""
    from db import session

    if not train_nos:
        with session(db_path) as con:
            train_nos = all_train_nos(con)
    if not train_nos:
        return {}
    fetched = fetch_statuses(provider, train_nos)
    with session(db_path) as con:
        return store_statuses(con, fetched)


class AutoPoller:
    """Background thread that polls every tracked train in a database on an interval.
    Used by the UI so live mode needs no separate terminal."""

    def __init__(self, db_path: str, provider: LiveStatusProvider, interval_s: int = 3600):
        self.db_path, self.provider, self.interval_s = db_path, provider, interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_run: datetime | None = None
        self.last_result: dict[str, int | str] = {}

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="auto-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.last_result = poll_db(self.db_path, self.provider)
            except Exception as e:  # keep the thread alive; report in the UI
                self.last_result = {"*": f"error: {e}"}
            self.last_run = datetime.now().replace(microsecond=0)
            self._stop.wait(self.interval_s)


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
        res = poll_db(args.db or config.db_path(), provider, args.trains)
        if not res:
            raise SystemExit("No trains in the database yet. Pass --trains 12951 ... to start tracking some.")
        ok = sum(v for v in res.values() if isinstance(v, int))
        errs = sum(1 for v in res.values() if isinstance(v, str))
        log.info("%s: %d rows written, %d trains failed", datetime.now().isoformat(timespec="seconds"), ok, errs)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()

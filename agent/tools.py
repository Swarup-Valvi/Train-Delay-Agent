"""Tools the LLM can call. Every number returned comes from SQL or the provider;
the model only phrases it."""
from __future__ import annotations

import json
import time
from datetime import date, datetime
from typing import Any, Callable

import duckdb

from db import one

from analytics.insights import insights
from analytics.queries import MIN_RUNS, day_time_pattern, train_summary, worst_stations
from ingest.provider import LiveStatusProvider, ProviderError

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_train",
        "description": "Find trains by number (e.g. '12951') or by part of the name (e.g. 'rajdhani'). "
                       "Use this first when the user gives a name, or to confirm a number exists.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Train number or name fragment"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_live_status",
        "description": "Current running status of a train: last station reached and current delay. "
                       "last_station_code is the train's current/last reported position; fetched_at is when the status "
                       "was fetched (say 'as of <time>'), not an arrival time. If message is set (e.g. not started yet), "
                       "relay it. If the live source fails, returns live_ok=false with the last stored observation and its time.",
        "input_schema": {
            "type": "object",
            "properties": {"train_no": {"type": "string"}},
            "required": ["train_no"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_delay_summary",
        "description": "Historical delay stats at the final destination (one value per run): runs, late runs, "
                       "% late, average/median/max delay, plus a breakdown by weekday. Use for 'how often is it late' "
                       "and 'is it worse on certain days'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "train_no": {"type": "string"},
                "last_n": {"type": ["integer", "null"], "description": "Only the last N observed runs; null for all"},
            },
            "required": ["train_no", "last_n"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_worst_stations",
        "description": "Stations on the train's route that add the most delay on average, with % of runs late there. "
                       "Present them in the given rank order.",
        "input_schema": {
            "type": "object",
            "properties": {
                "train_no": {"type": "string"},
                "top": {"type": "integer", "description": "How many stations to return (1-10)"},
            },
            "required": ["train_no", "top"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_insights",
        "description": "Statistical insights for a train, ranked most useful first. Use for 'why/what should I expect/"
                       "is it getting worse/what does this mean' questions and whenever a train is running now. "
                       "Facts: projection (given today's delay at its last stop, how late similar past runs reached "
                       "the destination: median and 10th-90th percentile range, with similar_runs), how_unusual_today "
                       "(percentile of today's delay vs this stop's history), late_rate (with a 95% confidence range "
                       "ci95_low-ci95_high), typical_delay (median, p90 = 1 in 10 runs is later than this), trend "
                       "(last 14 days vs previous 30), weekday_effect. Only call a trend or weekday pattern real if its "
                       "significant=true; otherwise say there's no clear pattern. include_live=true uses the current "
                       "live position (reuses a recent get_live_status result). If the user states where the train is and how "
                       "late (e.g. '20 min late at Ratlam'), pass station and delay_min instead and include_live=false.",
        "input_schema": {
            "type": "object",
            "properties": {
                "train_no": {"type": "string"},
                "include_live": {"type": "boolean"},
                "station": {"type": ["string", "null"],
                            "description": "Stop the user says the train is at (name or code), else null"},
                "delay_min": {"type": ["integer", "null"],
                              "description": "Delay the user says it has at that stop, else null"},
            },
            "required": ["train_no", "include_live", "station", "delay_min"],
            "additionalProperties": False,
        },
    },
]


def _jsonable(o: Any) -> Any:
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    if hasattr(o, "item"):  # numpy scalars
        return o.item()
    raise TypeError(type(o))


def _records(df) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _is_synthetic(con, train_no: str) -> bool:
    r = one(con, "SELECT source FROM trains WHERE train_no = ?", [train_no])
    return bool(r) and r[0] == "synthetic"


class Tools:
    def __init__(self, con: duckdb.DuckDBPyConnection | Callable[[], Any], provider: LiveStatusProvider):
        """`con` is an open connection, or a factory returning a context manager
        (e.g. db.session) so each tool call opens and releases the database."""
        self._con_factory = con if callable(con) and not isinstance(con, duckdb.DuckDBPyConnection) else None
        self.con = None if self._con_factory else con
        self.provider = provider
        self._live_cache: dict[str, tuple[float, dict]] = {}   # train_no -> (time, status)
        self._fns: dict[str, Callable[..., dict]] = {
            "search_train": self.search_train,
            "get_live_status": self.get_live_status,
            "get_delay_summary": self.get_delay_summary,
            "get_worst_stations": self.get_worst_stations,
            "get_insights": self.get_insights,
        }

    # ---- dispatch -------------------------------------------------------
    def run(self, name: str, args: dict) -> str:
        """Execute a tool and return JSON text. Raises KeyError for unknown tools."""
        fn = self._fns[name]
        if self._con_factory is None:
            return json.dumps(fn(**args), default=_jsonable)
        with self._con_factory() as con:
            self.con = con
            try:
                return json.dumps(fn(**args), default=_jsonable)
            finally:
                self.con = None

    def _unknown(self, train_no: str) -> dict | None:
        if not one(self.con, "SELECT 1 FROM trains WHERE train_no = ?", [train_no]):
            return {"error": f"Train {train_no} not found. Try search_train."}
        return None

    # ---- tools ----------------------------------------------------------
    def search_train(self, query: str) -> dict:
        """Exact number, or every word of the query found in the train name or in
        the full name/code of its origin or destination station."""
        q = query.strip()
        words = [w for w in q.split() if w]
        conds = " AND ".join(
            f"(t.name ILIKE '%' || $w{i} || '%' OR o.name ILIKE '%' || $w{i} || '%' OR d.name ILIKE '%' || $w{i} || '%'"
            # abbreviated names (SHTBDI, RJDHNI): compare without vowels
            f" OR regexp_replace(lower(t.name), '[aeiou ]', '', 'g') LIKE '%' || "
            f"regexp_replace(lower($w{i}), '[aeiou ]', '', 'g') || '%'"
            f" OR t.origin = upper($w{i}) OR t.destination = upper($w{i}))" for i in range(len(words))) or "FALSE"
        params = {"q": q, **{f"w{i}": w for i, w in enumerate(words)}}
        rows = self.con.execute(f"""
            SELECT t.train_no, t.name, t.origin, o.name AS origin_name,
                   t.destination, d.name AS destination_name, t.source
            FROM trains t
            LEFT JOIN stations o ON o.station_code = t.origin
            LEFT JOIN stations d ON d.station_code = t.destination
            WHERE t.train_no = $q OR ({conds})
            ORDER BY (t.train_no = $q) DESC, t.train_no
            LIMIT 10
        """, params).df()
        recs = _records(rows)
        for r in recs:
            r["synthetic"] = r.pop("source") == "synthetic"
        return {"query": q, "matches": recs}

    def get_live_status(self, train_no: str) -> dict:
        if err := self._unknown(train_no):
            return err
        try:
            s = self.provider.get_status(train_no)
            out = {"live_ok": True, **s.to_dict()}
            self._live_cache[train_no] = (time.monotonic(), out)
            return out
        except ProviderError as e:
            error = str(e)
        except Exception as e:  # any failure of the live source is reported, never hidden
            error = f"{type(e).__name__}: {e}"
        last = one(self.con, """
            SELECT run_date, station_code, delay_min, observed_at, source
            FROM observations WHERE train_no = ? AND delay_min IS NOT NULL
            -- latest poll, latest run, furthest station (one poll writes many rows
            -- with the same observed_at)
            ORDER BY observed_at DESC, run_date DESC, seq DESC LIMIT 1
        """, [train_no])
        out = {"live_ok": False, "error": f"Live source '{self.provider.name}' failed: {error}",
               "last_observation": None}
        if last:
            out["last_observation"] = dict(zip(
                ["run_date", "station_code", "delay_min", "observed_at", "source"], last))
            out["last_observation"]["synthetic"] = last[4] == "synthetic"
        return out

    def get_delay_summary(self, train_no: str, last_n: int | None = None) -> dict:
        if err := self._unknown(train_no):
            return err
        s = train_summary(self.con, train_no, last_n=last_n)
        s["synthetic"] = _is_synthetic(self.con, train_no)
        s["min_runs_for_stats"] = MIN_RUNS
        if s["enough_history"]:
            s["by_weekday"] = _records(day_time_pattern(self.con, train_no)["by_weekday"])
        return s

    def get_worst_stations(self, train_no: str, top: int = 3) -> dict:
        if err := self._unknown(train_no):
            return err
        top = max(1, min(int(top), 10))
        df = worst_stations(self.con, train_no, top=top)
        runs = train_summary(self.con, train_no)["runs"]
        out = {"train_no": train_no, "runs": runs, "synthetic": _is_synthetic(self.con, train_no),
               "enough_history": runs >= MIN_RUNS}
        if out["enough_history"]:
            out["stations"] = [{"rank": i, **r} for i, r in enumerate(_records(df), start=1)]
        return out

    LIVE_CACHE_S = 600

    def _live_position(self, train_no: str) -> dict | None:
        """Last stop reached on the current run and the delay there, from a recent
        live status (cached for 10 minutes to save API requests)."""
        cached = self._live_cache.get(train_no)
        if cached and time.monotonic() - cached[0] < self.LIVE_CACHE_S:
            status = cached[1]
        else:
            status = self.get_live_status(train_no)
        if not status.get("live_ok"):
            return None
        reached = [st for st in status.get("stations", []) if st.get("delay_min") is not None]
        if not reached:
            return None
        last = reached[-1]
        return {"last_station_code": last["station_code"], "delay_min": last["delay_min"],
                "run_date": status.get("run_date"), "synthetic": status.get("synthetic")}

    def _station_on_route(self, train_no: str, station: str) -> str | None:
        """Resolve a stop name or code to a station code on this train's route."""
        r = one(self.con, """
            SELECT o.station_code FROM (SELECT DISTINCT station_code, seq FROM observations WHERE train_no = $t) o
            LEFT JOIN stations s USING (station_code)
            WHERE o.station_code = upper($q) OR s.name ILIKE $q || '%' OR s.name ILIKE '%' || $q || '%'
            ORDER BY (o.station_code = upper($q)) DESC, (s.name ILIKE $q || '%') DESC, o.seq
            LIMIT 1
        """, {"t": train_no, "q": station.strip()})
        return r[0] if r else None

    def get_insights(self, train_no: str, include_live: bool = False,
                     station: str | None = None, delay_min: int | None = None) -> dict:
        if err := self._unknown(train_no):
            return err
        if station and delay_min is not None:
            code = self._station_on_route(train_no, station)
            if code is None:
                return {"error": f"'{station}' is not a stop on train {train_no}'s route in the data."}
            live = {"last_station_code": code, "delay_min": int(delay_min), "source": "stated by user"}
            include_live = True
        else:
            live = self._live_position(train_no) if include_live else None
        out = insights(self.con, train_no, live=live)
        out["synthetic"] = _is_synthetic(self.con, train_no)
        if include_live:
            out["live_used"] = live
            if live is None:
                out["live_note"] = "No usable live position (not running, not started, or live source failed)."
        return out

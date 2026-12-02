"""Tools the LLM can call. Every number returned comes from SQL or the provider;
the model only phrases it."""
from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Callable

import duckdb

from db import one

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
        self._fns: dict[str, Callable[..., dict]] = {
            "search_train": self.search_train,
            "get_live_status": self.get_live_status,
            "get_delay_summary": self.get_delay_summary,
            "get_worst_stations": self.get_worst_stations,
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
        q = query.strip()
        rows = self.con.execute("""
            SELECT t.train_no, t.name, t.origin, o.name AS origin_name,
                   t.destination, d.name AS destination_name, t.source
            FROM trains t
            LEFT JOIN stations o ON o.station_code = t.origin
            LEFT JOIN stations d ON d.station_code = t.destination
            WHERE t.train_no = $q OR t.name ILIKE '%' || $q || '%'
            ORDER BY (t.train_no = $q) DESC, t.train_no
            LIMIT 10
        """, {"q": q}).df()
        recs = _records(rows)
        for r in recs:
            r["synthetic"] = r.pop("source") == "synthetic"
        return {"query": q, "matches": recs}

    def get_live_status(self, train_no: str) -> dict:
        if err := self._unknown(train_no):
            return err
        try:
            s = self.provider.get_status(train_no)
            return {"live_ok": True, **s.to_dict()}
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

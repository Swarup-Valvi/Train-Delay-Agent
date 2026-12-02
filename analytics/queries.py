"""Delay analytics. Every number shown to a user comes from these SQL queries.

Rules:
  * A run is "late" when its delay is strictly greater than `late_threshold`
    minutes (default 15, override with the LATE_THRESHOLD_MIN env var).
  * Train-level stats use the delay at the final destination, one value per run.
  * Results always carry the sample size; under MIN_RUNS runs, they are
    flagged as not enough history.
"""
from __future__ import annotations

import os
from typing import Any

import duckdb

from db import one
import pandas as pd

LATE_THRESHOLD = int(os.environ.get("LATE_THRESHOLD_MIN", "15"))
MIN_RUNS = 5
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# One row per observed run: the delay at the train's destination station.
_FINAL_RUNS = """
SELECT o.run_date, o.delay_min, o.sched_arr, o.source
FROM observations o
JOIN trains t ON t.train_no = o.train_no AND t.destination = o.station_code
WHERE o.train_no = $train_no AND o.delay_min IS NOT NULL
"""


def _threshold(late_threshold: int | None) -> int:
    return LATE_THRESHOLD if late_threshold is None else late_threshold


def train_summary(con: duckdb.DuckDBPyConnection, train_no: str,
                  last_n: int | None = None, late_threshold: int | None = None) -> dict[str, Any]:
    """Destination-delay summary over the last `last_n` observed runs (all if None)."""
    thr = _threshold(late_threshold)
    limit = "" if last_n is None else f"LIMIT {int(last_n)}"
    row = one(con, f"""
        WITH runs AS ({_FINAL_RUNS} ORDER BY run_date DESC {limit})
        SELECT count(*), count(*) FILTER (WHERE delay_min > $thr),
               avg(delay_min), median(delay_min), max(delay_min),
               min(run_date), max(run_date), string_agg(DISTINCT source, ',')
        FROM runs
    """, {"train_no": train_no, "thr": thr})
    runs, late, avg, med, worst, first, last, sources = row
    out = {
        "train_no": train_no,
        "runs": runs,
        "late_runs": late,
        "late_threshold_min": thr,
        "pct_late": round(100 * late / runs, 1) if runs else None,
        "avg_delay_min": round(avg, 1) if avg is not None else None,
        "median_delay_min": med,
        "max_delay_min": worst,
        "first_run": first,
        "last_run": last,
        "sources": sorted(sources.split(",")) if sources else [],
        "enough_history": runs >= MIN_RUNS,
    }
    out["sample_text"] = _sample_text(out)
    return out


def _sample_text(s: dict[str, Any]) -> str:
    if s["runs"] == 0:
        return "No observed runs."
    if not s["enough_history"]:
        return f"Not enough history: only {s['runs']} observed run(s) (need {MIN_RUNS})."
    return f"Late in {s['late_runs']} of last {s['runs']} observed runs."


def station_delays(con: duckdb.DuckDBPyConnection, train_no: str,
                   late_threshold: int | None = None) -> pd.DataFrame:
    """Per-station stats along the route, in route order.

    added_delay is the change in delay since the previous stop on the same run,
    i.e. how much delay a section contributes (NULL for the origin).
    """
    thr = _threshold(late_threshold)
    return con.execute("""
        WITH o AS (
            SELECT station_code, seq, delay_min,
                   delay_min - lag(delay_min) OVER (PARTITION BY run_date ORDER BY seq) AS added
            FROM observations
            WHERE train_no = $train_no AND delay_min IS NOT NULL
        )
        SELECT o.seq, o.station_code, s.name AS station_name,
               count(*) AS runs,
               count(*) FILTER (WHERE delay_min > $thr) AS late_runs,
               round(100.0 * count(*) FILTER (WHERE delay_min > $thr) / count(*), 1) AS pct_late,
               round(avg(delay_min), 1) AS avg_delay_min,
               round(avg(added), 1) AS avg_added_delay_min
        FROM o LEFT JOIN stations s USING (station_code)
        GROUP BY ALL
        ORDER BY seq
    """, {"train_no": train_no, "thr": thr}).df()


def worst_stations(con: duckdb.DuckDBPyConnection, train_no: str, top: int = 3,
                   late_threshold: int | None = None) -> pd.DataFrame:
    """Stations that add the most delay on average (origin excluded)."""
    df = station_delays(con, train_no, late_threshold)
    df = df[df["avg_added_delay_min"].notna()]
    return df.sort_values(["avg_added_delay_min", "pct_late"], ascending=False).head(top).reset_index(drop=True)


def day_time_pattern(con: duckdb.DuckDBPyConnection, train_no: str,
                     late_threshold: int | None = None) -> dict[str, pd.DataFrame]:
    """Destination delay by weekday of departure, and by scheduled arrival hour.

    Each row has its own `runs` count so small groups are visible.
    """
    thr = _threshold(late_threshold)
    params = {"train_no": train_no, "thr": thr}
    agg = """count(*) AS runs,
             count(*) FILTER (WHERE delay_min > $thr) AS late_runs,
             round(100.0 * count(*) FILTER (WHERE delay_min > $thr) / count(*), 1) AS pct_late,
             round(avg(delay_min), 1) AS avg_delay_min"""
    by_day = con.execute(f"""
        SELECT isodow(run_date) AS dow, {agg} FROM ({_FINAL_RUNS}) GROUP BY dow ORDER BY dow
    """, params).df()
    by_day.insert(1, "weekday", [WEEKDAYS[d - 1] for d in by_day["dow"]])
    by_hour = con.execute(f"""
        SELECT hour(sched_arr) AS sched_hour, {agg} FROM ({_FINAL_RUNS}) GROUP BY sched_hour ORDER BY sched_hour
    """, params).df()
    return {"by_weekday": by_day, "by_hour": by_hour}

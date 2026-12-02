"""Statistical insights on top of the raw delay history.

The model only phrases these; every number and every "is this a real pattern?"
decision is made here, with the sample size and uncertainty attached.

1. distribution   median, p90 and interquartile range of destination delay
2. late_rate      % late with a Wilson 95% confidence interval
3. weekday_effect chi-square test: are some weekdays really worse?
4. trend          last 14 days vs the 30 before them (Mann-Whitney U test)
5. how_unusual    today's delay at a station vs that station's history (percentile)
6. projection     given today's delay at a station, how late do similar past runs
                  arrive at the destination?
7. insights       ranked list of the facts above that the data supports
"""
from __future__ import annotations

import math
from datetime import timedelta
from typing import Any

import duckdb
import numpy as np
from scipy import stats

from analytics.queries import LATE_THRESHOLD, MIN_RUNS, WEEKDAYS, _FINAL_RUNS

ALPHA = 0.05            # significance level for "this pattern is real"
RECENT_DAYS = 14
BASELINE_DAYS = 30
SIMILAR_WINDOW = (10, 20)   # ± minutes for "similar runs", widened if too few


def _thr(t: int | None) -> int:
    return LATE_THRESHOLD if t is None else t


def _dest_runs(con: duckdb.DuckDBPyConnection, train_no: str):
    return con.execute(f"SELECT run_date, delay_min FROM ({_FINAL_RUNS}) ORDER BY run_date",
                       {"train_no": train_no}).df()


def _r(x, nd=1):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


# ---- 1. distribution --------------------------------------------------------

def distribution(con, train_no: str) -> dict[str, Any]:
    d = _dest_runs(con, train_no)["delay_min"].to_numpy(dtype=float)
    n = len(d)
    out: dict[str, Any] = {"runs": n, "enough_history": n >= MIN_RUNS}
    if n >= MIN_RUNS:
        p25, p50, p75, p90 = np.percentile(d, [25, 50, 75, 90])
        out.update(median_min=_r(p50), p25_min=_r(p25), p75_min=_r(p75), p90_min=_r(p90),
                   mean_min=_r(d.mean()), max_min=int(d.max()))
    return out


# ---- 2. late rate with confidence interval ---------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion, as percentages."""
    if n == 0:
        return (0.0, 100.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(100 * max(0.0, centre - half), 1), round(100 * min(1.0, centre + half), 1))


def late_rate(con, train_no: str, late_threshold: int | None = None) -> dict[str, Any]:
    thr = _thr(late_threshold)
    d = _dest_runs(con, train_no)["delay_min"].to_numpy()
    n, k = len(d), int((d > thr).sum())
    out = {"runs": n, "late_runs": k, "late_threshold_min": thr, "enough_history": n >= MIN_RUNS}
    if n >= MIN_RUNS:
        lo, hi = wilson(k, n)
        out.update(pct_late=round(100 * k / n, 1), ci95_low=lo, ci95_high=hi)
    return out


# ---- 3. weekday effect --------------------------------------------------------

def weekday_effect(con, train_no: str, late_threshold: int | None = None) -> dict[str, Any]:
    """Chi-square test of independence between weekday and late/on-time.

    Only weekdays with runs are included. The test is reported as unreliable
    when expected counts are small (any expected cell < 5).
    """
    thr = _thr(late_threshold)
    df = _dest_runs(con, train_no)
    out: dict[str, Any] = {"runs": len(df)}
    if len(df) < MIN_RUNS:
        return {**out, "testable": False, "reason": "not enough runs"}
    df["dow"] = df["run_date"].map(lambda x: x.isoweekday())
    df["late"] = df["delay_min"] > thr
    tab = df.groupby("dow")["late"].agg(["sum", "count"])
    table = np.array([tab["sum"], tab["count"] - tab["sum"]]).T  # rows: weekday, cols: late, on time
    by_day = [{"weekday": WEEKDAYS[i - 1], "runs": int(c), "late_runs": int(s),
               "pct_late": round(100 * s / c, 1)} for i, s, c in zip(tab.index, tab["sum"], tab["count"])]
    out["by_weekday"] = by_day
    if len(tab) < 2 or table[:, 0].sum() == 0 or table[:, 1].sum() == 0:
        return {**out, "testable": False, "reason": "no variation to test"}
    chi2, p, _dof, expected = stats.chi2_contingency(table)
    reliable = bool((expected >= 5).all())
    sig = bool(p < ALPHA and reliable)
    out.update(testable=True, p_value=round(float(p), 4), reliable=reliable, significant=sig)
    if not reliable:
        out["reason"] = "too few runs per weekday for a reliable test"
    if sig:
        worst = max(by_day, key=lambda r: r["pct_late"])
        best = min(by_day, key=lambda r: r["pct_late"])
        out.update(worst_day=worst, best_day=best)
    return out


# ---- 4. trend ---------------------------------------------------------------

def trend(con, train_no: str) -> dict[str, Any]:
    """Destination delay in the last RECENT_DAYS vs the BASELINE_DAYS before.

    Windows are anchored on the latest run in the data (historical data may
    end long before today).
    """
    df = _dest_runs(con, train_no)
    if df.empty:
        return {"testable": False, "reason": "no runs"}
    last = df["run_date"].max()
    rec_start = last - timedelta(days=RECENT_DAYS - 1)
    base_start = rec_start - timedelta(days=BASELINE_DAYS)
    recent = df[df["run_date"] >= rec_start]["delay_min"].to_numpy(dtype=float)
    base = df[(df["run_date"] >= base_start) & (df["run_date"] < rec_start)]["delay_min"].to_numpy(dtype=float)
    out: dict[str, Any] = {"recent_from": rec_start, "recent_to": last, "recent_runs": len(recent),
                           "baseline_from": base_start, "baseline_runs": len(base)}
    if len(recent) < MIN_RUNS or len(base) < MIN_RUNS:
        return {**out, "testable": False, "reason": "not enough runs in one of the windows"}
    _, p = stats.mannwhitneyu(recent, base, alternative="two-sided")
    rm, bm = float(np.median(recent)), float(np.median(base))
    sig = bool(p < ALPHA)
    out.update(testable=True, recent_median_min=_r(rm), baseline_median_min=_r(bm),
               p_value=round(float(p), 4), significant=sig,
               direction=("worse" if rm > bm else "better") if sig else "no clear change")
    return out


# ---- 5. how unusual is today ---------------------------------------------------

def how_unusual(con, train_no: str, station_code: str, delay_min: int) -> dict[str, Any]:
    """Percentile of `delay_min` among this train's past delays at this station."""
    hist = con.execute("""
        SELECT delay_min FROM observations
        WHERE train_no = ? AND station_code = ? AND delay_min IS NOT NULL
    """, [train_no, station_code]).df()["delay_min"].to_numpy(dtype=float)
    n = len(hist)
    out: dict[str, Any] = {"station_code": station_code, "delay_min": delay_min, "runs": n,
                           "enough_history": n >= MIN_RUNS}
    if n >= MIN_RUNS:
        out.update(percentile=round(float(stats.percentileofscore(hist, delay_min, kind="weak")), 1),
                   station_median_min=_r(np.median(hist)))
    return out


# ---- 6. projection to the destination ----------------------------------------

def projection(con, train_no: str, station_code: str, delay_min: int,
               exclude_run: Any = None) -> dict[str, Any]:
    """How late did past runs arrive when they were about this late at this station?

    Empirical conditional distribution: runs whose delay at `station_code` was
    within ±10 min of `delay_min` (±20 if fewer than MIN_RUNS such runs).
    """
    df = con.execute(f"""
        SELECT s.run_date, s.delay_min AS at_station, f.delay_min AS at_dest
        FROM observations s
        JOIN ({_FINAL_RUNS}) f USING (run_date)
        WHERE s.train_no = $train_no AND s.station_code = $st AND s.delay_min IS NOT NULL
    """, {"train_no": train_no, "st": station_code}).df()
    if exclude_run is not None:
        df = df[df["run_date"].astype(str).str[:10] != str(exclude_run)[:10]]
    out: dict[str, Any] = {"station_code": station_code, "delay_now_min": delay_min}
    for w in SIMILAR_WINDOW:
        sim = df[(df["at_station"] - delay_min).abs() <= w]["at_dest"].to_numpy(dtype=float)
        if len(sim) >= MIN_RUNS:
            p10, p50, p90 = np.percentile(sim, [10, 50, 90])
            return {**out, "enough_history": True, "window_min": w, "similar_runs": len(sim),
                    "dest_median_min": _r(p50), "dest_p10_min": _r(p10), "dest_p90_min": _r(p90),
                    "pct_late_at_dest": round(100 * float((sim > LATE_THRESHOLD).mean()), 1)}
    return {**out, "enough_history": False, "similar_runs": int(len(df[(df["at_station"] - delay_min).abs()
                                                                         <= SIMILAR_WINDOW[-1]]))}


# ---- 7. ranked insights --------------------------------------------------------

def insights(con, train_no: str, live: dict | None = None) -> dict[str, Any]:
    """Facts the data supports, most useful first. Each fact keeps its numbers
    and sample size; patterns that fail their significance test are reported
    as 'no clear pattern' rather than dropped silently."""
    facts: list[dict[str, Any]] = []
    lr = late_rate(con, train_no)
    if not lr["enough_history"]:
        return {"train_no": train_no, "enough_history": False, "runs": lr["runs"], "min_runs": MIN_RUNS,
                "facts": []}

    if live and live.get("last_station_code") and live.get("delay_min") is not None:
        st, dl = live["last_station_code"], int(live["delay_min"])
        pj = projection(con, train_no, st, dl, exclude_run=live.get("run_date"))
        if pj["enough_history"]:
            facts.append({"kind": "projection", **pj})
        hu = how_unusual(con, train_no, st, dl)
        if hu["enough_history"]:
            facts.append({"kind": "how_unusual_today", **hu})

    facts.append({"kind": "late_rate", **lr})
    facts.append({"kind": "typical_delay", **distribution(con, train_no)})

    tr = trend(con, train_no)
    facts.append({"kind": "trend", **tr})

    wd = weekday_effect(con, train_no)
    wd_fact = {k: v for k, v in wd.items() if k != "by_weekday"}
    facts.append({"kind": "weekday_effect", **wd_fact})

    return {"train_no": train_no, "enough_history": True, "runs": lr["runs"],
            "significance_level": ALPHA, "facts": facts}

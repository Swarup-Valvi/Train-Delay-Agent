"""Insight tests; expected values hand-computed in the comments."""
from datetime import date, datetime, timedelta

import pytest

from analytics.insights import (distribution, how_unusual, insights, late_rate, projection, trend,
                                weekday_effect, wilson)
from db import connect, upsert_observations
from tests.test_queries import DELAYS, _rows


def _con(delays_by_run, start=date(2026, 1, 5)):
    c = connect(":memory:")
    c.execute("INSERT INTO trains VALUES ('T1','Test','A','C','test')")
    upsert_observations(c, _rows("T1", delays_by_run, start=start))
    return c


@pytest.fixture
def con():
    # Same 6 runs as test_queries: dest delays 20,15,5,40,0,50 ; at B: 10,5,5,30,0,20
    return _con(DELAYS)


def test_wilson():
    # k=3,n=6: p=.5, z²=3.8416, den=1.64027, centre=.5,
    # half=1.96*sqrt(.25/6 + 3.8416/144)/1.64027 = .31239 -> 18.8% .. 81.2%
    assert wilson(3, 6) == (18.8, 81.2)
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 100.0


def test_late_rate_has_ci(con):
    r = late_rate(con, "T1")
    assert (r["late_runs"], r["runs"], r["pct_late"]) == (3, 6, 50.0)
    assert (r["ci95_low"], r["ci95_high"]) == (18.8, 81.2)


def test_distribution(con):
    # sorted 0,5,15,20,40,50 (numpy linear): p25=7.5 p50=17.5 p75=35 p90=45
    d = distribution(con, "T1")
    assert (d["p25_min"], d["median_min"], d["p75_min"], d["p90_min"]) == (7.5, 17.5, 35.0, 45.0)
    assert d["max_min"] == 50


def test_projection(con):
    # at B within ±10 of 10 -> B in [0,20]: runs B=10,5,5,0,20 -> dest 20,15,5,0,50
    # sorted 0,5,15,20,50: p10=2, median=15, p90=38; late (>15): 20,50 -> 40%
    p = projection(con, "T1", "B", 10)
    assert p["enough_history"] and p["window_min"] == 10 and p["similar_runs"] == 5
    assert (p["dest_p10_min"], p["dest_median_min"], p["dest_p90_min"]) == (2.0, 15.0, 38.0)
    assert p["pct_late_at_dest"] == 40.0
    # at B=30: ±10 -> 2 runs, ±20 -> 3 runs -> not enough
    assert projection(con, "T1", "B", 30)["enough_history"] is False


def test_projection_excludes_current_run(con):
    # excluding the 2026-01-05 run (B=10, dest 20) leaves 4 similar runs -> widen to ±20 -> 5 runs
    p = projection(con, "T1", "B", 10, exclude_run=date(2026, 1, 5))
    assert p["window_min"] == 20 and p["similar_runs"] == 5


def test_how_unusual(con):
    # B history 10,5,5,30,0,20: <=20 is 5 of 6 -> 83.3th percentile; median 7.5
    h = how_unusual(con, "T1", "B", 20)
    assert h["percentile"] == 83.3 and h["station_median_min"] == 7.5


def _dest_only(dest_delays, start=date(2025, 1, 6)):
    """Runs A->C with given destination delays, one run per day."""
    return _con([(0, d, d) for d in dest_delays], start=start)


def test_weekday_effect_significant():
    # 30 weeks from a Monday; Sat & Sun always 60 min late, other days on time.
    # per day 30 runs; late total 60 -> expected late per day 8.57 >= 5 -> reliable
    delays = [60 if (i % 7) in (5, 6) else 0 for i in range(210)]
    w = weekday_effect(_dest_only(delays), "T1")
    assert w["testable"] and w["reliable"] and w["significant"] and w["p_value"] < 0.001
    assert w["worst_day"]["weekday"] in ("Sat", "Sun") and w["best_day"]["pct_late"] == 0.0


def test_weekday_effect_small_sample_not_reliable(con):
    w = weekday_effect(con, "T1")
    assert w["testable"] and not w["reliable"] and not w["significant"]


def test_trend_worse_and_flat():
    # 30 baseline days at 5 min then 14 recent days at 40 min
    t = trend(_dest_only([5] * 30 + [40] * 14), "T1")
    assert t["significant"] and t["direction"] == "worse"
    assert (t["recent_median_min"], t["baseline_median_min"]) == (40.0, 5.0)
    assert (t["recent_runs"], t["baseline_runs"]) == (14, 30)
    flat = trend(_dest_only([10, 20] * 22), "T1")
    assert not flat["significant"] and flat["direction"] == "no clear change"


def test_insights_ranked_with_live(con):
    r = insights(con, "T1", live={"last_station_code": "B", "delay_min": 10})
    kinds = [f["kind"] for f in r["facts"]]
    assert kinds[:2] == ["projection", "how_unusual_today"]
    assert {"late_rate", "typical_delay", "trend", "weekday_effect"} <= set(kinds)


def test_insights_not_enough_history():
    c = _con(DELAYS[:3])
    r = insights(c, "T1")
    assert r["enough_history"] is False and r["facts"] == []


def test_planted_weekend_effect_detected_with_enough_history():
    """The generator plants a weekend effect. With 60 days it is often not significant
    (that caution is the point); with a year of runs the test should find it."""
    from db.seed import generate
    c = connect(":memory:")
    generate(c, seed=42, days=365, end=date(2026, 1, 31))
    found = [no for no in ("12301", "12302", "12309", "12423")
             if weekday_effect(c, no).get("significant")]
    assert found, "expected at least one route to show a significant weekday effect"

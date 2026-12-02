"""Analytics tests against a tiny hand-built dataset; expected values computed by hand."""
from datetime import date, datetime, timedelta

import pytest

from analytics.queries import day_time_pattern, station_delays, train_summary, worst_stations
from db import connect, upsert_observations

# Train T1: A -> B -> C (destination C). Six runs, 2026-01-05 (Mon) .. 2026-01-10 (Sat).
# Delays per run at (A, B, C):
DELAYS = [
    (0, 10, 20),   # Mon  late (20 > 15)
    (0, 5, 15),    # Tue  NOT late (15 is not > 15)
    (5, 5, 5),     # Wed
    (0, 30, 40),   # Thu  late
    (0, 0, 0),     # Fri
    (10, 20, 50),  # Sat  late
]
# Destination delays: 20,15,5,40,0,50 -> late 3/6, avg 130/6 = 21.67, median 17.5, max 50


def _rows(train, delays, start=date(2026, 1, 5)):
    rows = []
    for i, ds in enumerate(delays):
        run = start + timedelta(days=i)
        for seq, (code, d) in enumerate(zip("ABC", ds), start=1):
            sched = datetime(run.year, run.month, run.day, 8) + timedelta(hours=2 * (seq - 1))
            if d is None:
                rows.append((train, run, code, seq, sched, None, None, sched, "test"))
            else:
                rows.append((train, run, code, seq, sched, sched + timedelta(minutes=d), d, sched, "test"))
    return rows


@pytest.fixture
def con():
    c = connect(":memory:")
    c.execute("INSERT INTO stations VALUES ('A','Alpha'),('B','Bravo'),('C','Charlie')")
    c.execute("INSERT INTO trains VALUES ('T1','Test One','A','C','test'), ('T2','Test Two','A','C','test')")
    upsert_observations(c, _rows("T1", DELAYS))
    upsert_observations(c, _rows("T2", DELAYS[:3]))  # only 3 runs
    return c


def test_train_summary(con):
    s = train_summary(con, "T1")
    assert s["runs"] == 6
    assert s["late_runs"] == 3
    assert s["pct_late"] == 50.0
    assert s["avg_delay_min"] == 21.7
    assert s["median_delay_min"] == 17.5
    assert s["max_delay_min"] == 50
    assert s["first_run"] == date(2026, 1, 5) and s["last_run"] == date(2026, 1, 10)
    assert s["enough_history"]
    assert s["sample_text"] == "Late in 3 of last 6 observed runs."


def test_train_summary_last_n(con):
    # Last 5 runs: Sat 50, Fri 0, Thu 40, Wed 5, Tue 15 -> late 2, avg 22
    s = train_summary(con, "T1", last_n=5)
    assert (s["runs"], s["late_runs"], s["avg_delay_min"]) == (5, 2, 22.0)


def test_threshold_is_configurable(con):
    s = train_summary(con, "T1", late_threshold=10)  # 20,15,40,50 > 10
    assert s["late_runs"] == 4


def test_not_enough_history(con):
    s = train_summary(con, "T2")
    assert s["runs"] == 3 and not s["enough_history"]
    assert s["sample_text"].startswith("Not enough history")


def test_unknown_train(con):
    s = train_summary(con, "NOPE")
    assert s["runs"] == 0 and s["pct_late"] is None


def test_unreached_destination_not_counted(con):
    upsert_observations(con, _rows("T1", [(0, 10, None)], start=date(2026, 1, 11)))
    assert train_summary(con, "T1")["runs"] == 6


def test_station_delays(con):
    df = station_delays(con, "T1").set_index("station_code")
    # A: 0,0,5,0,0,10 -> late 0, avg 2.5
    # B: 10,5,5,30,0,20 -> late 2 (30,20), avg 70/6=11.7, added 10,5,0,30,0,10 -> 55/6=9.2
    # C: late 3, avg 21.7, added 10,10,0,10,0,30 -> 60/6=10.0
    assert list(df.index) == ["A", "B", "C"]
    assert df.loc["A", "late_runs"] == 0 and df.loc["A", "avg_delay_min"] == 2.5
    assert df.loc["B", "late_runs"] == 2 and df.loc["B", "pct_late"] == 33.3
    assert df.loc["B", "avg_delay_min"] == 11.7 and df.loc["B", "avg_added_delay_min"] == 9.2
    assert df.loc["C", "avg_added_delay_min"] == 10.0
    assert df.loc["C", "station_name"] == "Charlie"


def test_worst_stations(con):
    w = worst_stations(con, "T1")
    assert list(w["station_code"]) == ["C", "B"]  # origin excluded


def test_day_pattern(con):
    p = day_time_pattern(con, "T1")
    d = p["by_weekday"].set_index("weekday")
    assert list(d.index) == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    assert d.loc["Sat", "avg_delay_min"] == 50 and d.loc["Sat", "late_runs"] == 1
    assert d.loc["Tue", "late_runs"] == 0
    assert (d["runs"] == 1).all()
    h = p["by_hour"]
    assert list(h["sched_hour"]) == [12] and h.loc[0, "runs"] == 6


def test_synthetic_patterns_detectable():
    """Sanity: injected weekend effect shows up in the seeded data."""
    from db.seed import generate
    c = connect(":memory:")
    generate(c, seed=3, end=date(2026, 1, 31))
    d = day_time_pattern(c, "12951")["by_weekday"].set_index("weekday")
    assert d.loc[["Fri", "Sat", "Sun"], "avg_delay_min"].mean() > d.loc[["Mon", "Tue", "Wed"], "avg_delay_min"].mean()

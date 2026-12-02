from datetime import date, datetime

import pytest

from db import connect, upsert_observations
from db.seed import DAYS, ROUTES, generate


@pytest.fixture
def con():
    c = connect(":memory:")
    generate(c, seed=1, end=date(2026, 1, 31))
    return c


def test_twenty_trains_sixty_days(con):
    assert con.execute("SELECT count(*) FROM trains").fetchone()[0] == 20
    lo, hi = con.execute("SELECT min(run_date), max(run_date) FROM observations").fetchone()
    assert (hi - lo).days + 1 == DAYS


def test_everything_labelled_synthetic(con):
    assert con.execute("SELECT count(*) FROM observations WHERE source <> 'synthetic'").fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM trains WHERE source <> 'synthetic'").fetchone()[0] == 0


def test_seed_is_deterministic():
    a, b = connect(":memory:"), connect(":memory:")
    generate(a, seed=7, end=date(2026, 1, 31))
    generate(b, seed=7, end=date(2026, 1, 31))
    q = "SELECT * FROM observations ORDER BY train_no, run_date, seq"
    assert a.execute(q).fetchall() == b.execute(q).fetchall()


def test_seq_matches_route(con):
    route = dict((no, r) for no, _, r in ROUTES)["12951"]
    got = con.execute(
        "SELECT station_code FROM observations WHERE train_no='12951' "
        "AND run_date=(SELECT min(run_date) FROM observations WHERE train_no='12951') ORDER BY seq"
    ).fetchall()
    assert [g[0] for g in got] == route


def test_later_poll_updates_row():
    c = connect(":memory:")
    key = ("99999", date(2026, 1, 1), "NDLS", 1, datetime(2026, 1, 1, 8))
    upsert_observations(c, [key + (None, None, datetime(2026, 1, 1, 7), "mock")])
    upsert_observations(c, [key + (datetime(2026, 1, 1, 8, 30), 30, datetime(2026, 1, 1, 9), "mock")])
    rows = c.execute("SELECT delay_min FROM observations").fetchall()
    assert rows == [(30,)]

import io
import json
import urllib.error
from datetime import date, datetime
from pathlib import Path

import pytest

from db import connect, one
from db.seed import generate
from ingest import rapidapi
from ingest.collect import poll_once, rows_from_status
from ingest.provider import MockProvider, ProviderError
from ingest.rapidapi import RapidApiIrctcProvider, parse_response

FIX = json.loads((Path(__file__).parent / "fixtures" / "rapidapi_live.json").read_text())
NOW = datetime(2026, 1, 11, 0, 30)


def test_parse_real_response():
    s = parse_response(FIX, "12951", NOW, "rapidapi-irctc")
    assert [st.station_code for st in s.stations] == ["MMCT", "BVI", "ST", "BRC", "RTM", "NAD", "KOTA", "NDLS"]
    assert not s.synthetic and s.run_date == "2026-12-02"
    # between stops: API's current position and delay are used
    assert s.last_station_code == "RMA" and s.delay_min == 2
    rtm = s.stations[4]
    assert rtm.sched_arr == datetime(2026, 12, 3, 0, 25)   # a_day=1 -> next day
    assert rtm.actual_arr == datetime(2026, 12, 3, 0, 37) and rtm.delay_min == 12
    assert s.stations[0].delay_min == 1 and s.stations[1].delay_min == 12
    kota = s.stations[6]
    assert kota.sched_arr == datetime(2026, 12, 3, 3, 15) and kota.actual_arr is None


def test_parse_not_started():
    body = json.loads((Path(__file__).parent / "fixtures" / "rapidapi_not_started.json").read_text())
    s = parse_response(body, "12951", NOW, "rapidapi-irctc")
    assert s.stations == [] and s.last_station_code is None and s.delay_min is None
    assert "hasn't started" in s.message


def test_parse_errors():
    with pytest.raises(ProviderError):
        parse_response({"status": False, "message": "Invalid train"}, "1", NOW, "x")
    with pytest.raises(ProviderError):
        parse_response({"status": True, "data": {"train_start_date": "2026-01-10"}}, "1", NOW, "x")
    with pytest.raises(ProviderError):
        parse_response({"status": True, "data": {"train_start_date": "garbage"}}, "1", NOW, "x")
    with pytest.raises(ProviderError):
        parse_response({"status": True}, "1", NOW, "x")


def test_missing_key_raises():
    with pytest.raises(ProviderError, match="RAPIDAPI_KEY"):
        RapidApiIrctcProvider(api_key="").get_status("12951")


def test_http_error_becomes_provider_error(monkeypatch):
    def boom(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {}, None)
    monkeypatch.setattr(rapidapi.urllib.request, "urlopen", boom)
    with pytest.raises(ProviderError, match="429.*request limit"):
        RapidApiIrctcProvider(api_key="k").get_status("12951")


def test_fetch_sends_headers(monkeypatch):
    seen = {}

    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake(req, timeout):
        seen["url"], seen["key"] = req.full_url, req.get_header("X-rapidapi-key")
        return R(json.dumps(FIX).encode())
    monkeypatch.setattr(rapidapi.urllib.request, "urlopen", fake)
    p = RapidApiIrctcProvider(api_key="k")
    s = p.get_status("12951")
    assert "trainNo=12951" in seen["url"] and seen["key"] == "k"
    assert s.source == "rapidapi-irctc" and p.last_meta["train_name"].startswith("Mumbai Central")


def test_mode_picks_db_and_provider(monkeypatch):
    import config
    monkeypatch.delenv("DATA_MODE", raising=False)
    monkeypatch.delenv("TRAIN_DB_PATH", raising=False)
    assert config.mode() == "demo" and config.db_path().endswith("data/demo.duckdb")
    assert config.provider().name == "mock"
    monkeypatch.setenv("DATA_MODE", "live")
    assert config.db_path().endswith("data/live.duckdb")
    assert config.provider().name == "rapidapi-irctc"
    monkeypatch.setenv("DATA_MODE", "prod")
    with pytest.raises(ValueError):
        config.mode()


def test_real_data_refused_in_synthetic_db():
    from db import DataMixError
    con = connect(":memory:")
    generate(con, seed=1, end=date(2026, 1, 31))
    res = poll_once(con, FixtureProvider(FIX), ["12951"])
    assert "refusing" in res["12951"]
    assert one(con, "SELECT count(*) FROM observations WHERE source = 'rapidapi-irctc'") == (0,)


def test_synthetic_seed_refused_in_real_db():
    from db import DataMixError
    con = connect(":memory:")
    poll_once(con, FixtureProvider(FIX), ["12951"])
    with pytest.raises(DataMixError):
        generate(con, seed=1, end=date(2026, 1, 31))


def test_mock_data_refused_in_real_db():
    con = connect(":memory:")
    poll_once(con, FixtureProvider(FIX), ["12951"])
    res = poll_once(con, MockProvider(now=datetime(2026, 2, 1, 12)), ["12951"])
    assert "refusing" in res["12951"]


# ---- poller --------------------------------------------------------------

class FixtureProvider(MockProvider):
    name = "rapidapi-irctc"

    def __init__(self, body, fail_for=()):
        self.body, self.fail_for = body, set(fail_for)
        self.last_meta = {"train_name": "MUMBAI RAJDHANI", "origin": "MMCT", "destination": "NDLS"}

    def get_status(self, train_no, run_date=None):
        if train_no in self.fail_for:
            raise ProviderError("down")
        return parse_response(self.body, train_no, NOW, self.name)


def test_rows_only_for_reached_stations():
    rows = rows_from_status(parse_response(FIX, "12951", NOW, "rapidapi-irctc"))
    assert [r[2] for r in rows] == ["MMCT", "BVI", "ST", "BRC", "RTM", "NAD"]
    assert all(r[8] == "rapidapi-irctc" for r in rows)


def test_poll_inserts_new_train_and_later_poll_updates():
    con = connect(":memory:")
    res = poll_once(con, FixtureProvider(FIX), ["12951"])
    assert res == {"12951": 6}
    assert one(con, "SELECT name, origin, destination, source FROM trains") == \
        ("MUMBAI RAJDHANI", "MMCT", "NDLS", "rapidapi-irctc")

    later = json.loads(json.dumps(FIX))
    kota = next(st for st in later["data"]["upcoming_stations"] if st["station_code"] == "KOTA")
    later["data"]["upcoming_stations"].remove(kota)
    kota.update(eta="03:40", arrival_delay=25)
    later["data"]["previous_stations"].append(kota)
    later["data"]["previous_stations"][5]["arrival_delay"] = 3  # NAD revised
    poll_once(con, FixtureProvider(later), ["12951"])
    got = dict(con.execute("SELECT station_code, delay_min FROM observations").fetchall())
    assert got == {"MMCT": 1, "BVI": 12, "ST": 8, "BRC": 11, "RTM": 12, "NAD": 3, "KOTA": 25}


def test_poll_not_started_tracks_train_but_writes_no_rows():
    con = connect(":memory:")
    body = json.loads((Path(__file__).parent / "fixtures" / "rapidapi_not_started.json").read_text())
    assert poll_once(con, FixtureProvider(body), ["12951"]) == {"12951": 0}
    assert one(con, "SELECT origin, destination FROM trains WHERE train_no='12951'") == ("MMCT", "NDLS")
    assert one(con, "SELECT count(*) FROM observations") == (0,)


def test_poll_continues_after_failure():
    con = connect(":memory:")
    res = poll_once(con, FixtureProvider(FIX, fail_for={"11111"}), ["11111", "12951"])
    assert res["11111"].startswith("error") and res["12951"] == 6


def test_mock_rows_labelled_synthetic():
    con = connect(":memory:")
    generate(con, seed=1, end=date(2026, 1, 31))
    poll_once(con, MockProvider(now=datetime(2026, 2, 1, 12)), ["12951"])
    srcs = {r[0] for r in con.execute(
        "SELECT DISTINCT source FROM observations WHERE run_date = '2026-02-01'").fetchall()}
    assert srcs == {"mock (synthetic)"}


def test_running_previous_day_used_when_today_not_started(monkeypatch):
    not_started = json.loads((Path(__file__).parent / "fixtures" / "rapidapi_not_started.json").read_text())
    days = []

    def fetch(self, train_no, start_day):
        days.append(start_day)
        return not_started if start_day == 0 else FIX
    monkeypatch.setattr(RapidApiIrctcProvider, "_fetch", fetch)
    s = RapidApiIrctcProvider(api_key="k").get_status("12951")
    assert days == [0, 1] and s.run_date == "2026-12-02" and s.last_station_code == "RMA"

    arrived = json.loads(json.dumps(FIX)); arrived["data"]["at_dstn"] = True
    monkeypatch.setattr(RapidApiIrctcProvider, "_fetch",
                        lambda self, n, d: not_started if d == 0 else arrived)
    s = RapidApiIrctcProvider(api_key="k").get_status("12951")
    assert s.stations == [] and "hasn't started" in s.message


def test_poll_db_and_autopoller(tmp_path):
    import time as _t
    from ingest.collect import AutoPoller, poll_db
    db = str(tmp_path / "live.duckdb")
    assert poll_db(db, FixtureProvider(FIX)) == {}           # nothing tracked yet
    assert poll_db(db, FixtureProvider(FIX), ["12951"]) == {"12951": 6}
    ap = AutoPoller(db, FixtureProvider(FIX), interval_s=3600)
    ap.start()
    for _ in range(50):
        if ap.last_run:
            break
        _t.sleep(0.1)
    ap.stop()
    assert ap.last_result == {"12951": 6}


def test_save_env(tmp_path, monkeypatch):
    import config
    f = tmp_path / ".env"
    f.write_text("A=1\nRAPIDAPI_KEY=old\n")
    config.save_env("RAPIDAPI_KEY", "new", f)
    config.save_env("DATA_MODE", "live", f)
    assert f.read_text() == "A=1\nRAPIDAPI_KEY=new\nDATA_MODE=live\n"
    import os
    assert os.environ["RAPIDAPI_KEY"] == "new"
    monkeypatch.delenv("RAPIDAPI_KEY"); monkeypatch.delenv("DATA_MODE")

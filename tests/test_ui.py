import os
from datetime import date

import pandas as pd
import pytest

from app.ui import badge, chart_frame, last_train_from_tools


def _s(runs, late=0, pct=None, avg=None):
    return {"runs": runs, "late_runs": late, "pct_late": pct, "avg_delay_min": avg, "enough_history": runs >= 5}


def test_badge():
    assert badge(_s(10, 7, 70.0, 23.4), True) == (
        "Late in 7 of last 10 observed runs (70%) · avg 23 min · SYNTHETIC DATA", "red")
    assert badge(_s(10, 1, 10.0, 5.0), False)[1] == "green"
    assert badge(_s(10, 3, 30.0, 12.0), False)[1] == "orange"
    assert badge(_s(3), False) == ("Not enough history (3 runs)", "gray")
    assert badge(_s(0), True)[0].startswith("No observed runs")


def test_chart_frame_keeps_route_order():
    df = pd.DataFrame({"seq": [1, 2], "station_code": ["MMCT", "BRC"]})
    assert list(chart_frame(df)["stop"]) == ["1 MMCT", "2 BRC"]


def test_last_train_from_tools():
    log = [{"input": {"train_no": "1"}}, {"input": {"query": "x"}}, {"input": {"train_no": "2"}}]
    assert last_train_from_tools(log) == "2"
    assert last_train_from_tools([{"input": {"query": "x"}}]) is None


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAIN_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("TRAIN_DB_PATH", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("RAPIDAPI_KEY", "")
    monkeypatch.setenv("DATA_MODE", "demo")
    import config
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")   # never touch the real .env
    return tmp_path


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file("../app/ui.py", default_timeout=60)


def test_demo_builds_its_own_data(app_env):
    at = _app().run()
    assert not at.exception
    assert (app_env / "demo.duckdb").exists()
    md = " ".join(m.value for m in at.markdown)
    assert "SYNTHETIC DATA" in md
    assert at.selectbox[0].value == "12951"
    assert any("Demo" in c.value for c in at.caption)
    assert any(t.label == "Gemini API key" for t in at.text_input)   # chat key form shown


def test_live_without_key_asks_for_it(app_env):
    at = _app().run()
    at.button_group[0].set_value("Live").run()
    assert not at.exception
    assert any(t.label == "RapidAPI key" for t in at.text_input)
    assert len(at.selectbox) == 0   # no trains in the live db yet


def test_live_track_a_train(app_env, monkeypatch):
    import json
    from pathlib import Path

    import config
    from ingest.rapidapi import parse_response
    from ingest.provider import LiveStatusProvider

    fix = json.loads((Path(__file__).parent / "fixtures" / "rapidapi_live.json").read_text())

    class Fake(LiveStatusProvider):
        name = "rapidapi-irctc"
        last_meta = {"train_name": "Mumbai Rajdhani", "origin": "MMCT", "destination": "NDLS"}

        def get_status(self, train_no, run_date=None):
            from datetime import datetime
            return parse_response(fix, train_no, datetime(2026, 12, 3, 2, 0), self.name)

    monkeypatch.setenv("RAPIDAPI_KEY", "k")
    monkeypatch.setattr(config, "provider", lambda m=None: Fake())
    at = _app().run()
    at.button_group[0].set_value("Live").run()
    track = next(t for t in at.text_input if t.label == "Track a train")
    track.set_value("12951")
    next(b for b in at.button if b.label == "Track & fetch").click().run()
    assert not at.exception, at.exception
    assert at.selectbox[0].value == "12951"
    assert any("Live" in c.value for c in at.caption)
    md = " ".join(m.value for m in at.markdown)
    assert "No observed runs" in md and "SYNTHETIC" not in md   # run still on its way
    assert any("Not enough history to chart" in i.value for i in at.info)


def test_fact_lines():
    from app.ui import fact_lines
    facts = [
        {"kind": "projection", "delay_now_min": 25, "station_code": "RTM", "similar_runs": 14,
         "dest_median_min": 32.0, "dest_p10_min": 18.0, "dest_p90_min": 50.0},
        {"kind": "late_rate", "pct_late": 50.0, "runs": 6, "ci95_low": 18.8, "ci95_high": 81.2},
        {"kind": "weekday_effect", "testable": True, "significant": False, "p_value": 0.4},
        {"kind": "trend", "testable": False, "reason": "not enough runs in one of the windows"},
    ]
    lines = fact_lines(facts)
    assert "14 similar past runs arrived a median of 32 min late (usually 18-50)" in lines[0]
    assert "95% range 19-81%" in lines[1]
    assert "no clear pattern (p=0.4)" in lines[2] and "can't tell yet" in lines[3]

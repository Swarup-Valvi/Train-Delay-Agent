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


def test_app_renders_without_api_key(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from db import connect
    from db.seed import generate

    db = tmp_path / "t.duckdb"
    c = connect(str(db)); generate(c, seed=1, end=date(2026, 1, 31)); c.close()
    monkeypatch.setenv("TRAIN_DB_PATH", str(db))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("DATA_MODE", "demo")
    import importlib, db as dbmod
    importlib.reload(dbmod)
    at = AppTest.from_file("../app/ui.py", default_timeout=30).run()
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "SYNTHETIC DATA" in md
    assert at.selectbox[0].value == "12951"
    assert any("Demo mode" in c.value for c in at.caption)

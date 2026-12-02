import json
from datetime import date, datetime
from types import SimpleNamespace as NS

import pytest

from agent.chat import ChatAgent
from agent.tools import Tools
from db import connect
from db.seed import generate
from ingest.provider import MockProvider


@pytest.fixture(scope="module")
def con():
    c = connect(":memory:")
    generate(c, seed=1, end=date(2026, 1, 31))
    c.execute("INSERT INTO trains VALUES ('T9','New Train','NDLS','LKO','test')")
    return c


@pytest.fixture
def tools(con):
    return Tools(con, MockProvider(now=datetime(2026, 2, 1, 12)))


def call(tools, name, **kw):
    return json.loads(tools.run(name, kw))


def test_search_by_number_and_name(tools):
    r = call(tools, "search_train", query="12951")
    assert r["matches"][0]["train_no"] == "12951" and r["matches"][0]["synthetic"]
    names = {m["train_no"] for m in call(tools, "search_train", query="rajdhani")["matches"]}
    assert {"12951", "12301", "12423"} <= names
    assert call(tools, "search_train", query="zzz")["matches"] == []


def test_live_status_ok(tools):
    r = call(tools, "get_live_status", train_no="12951")
    assert r["live_ok"] and r["synthetic"] and r["source"] == "mock"
    assert r["last_station_code"] in {"MMCT", "BRC", "RTM", "KOTA", "NDLS"}


def test_live_status_failure_falls_back(con):
    t = Tools(con, MockProvider(fail=True))
    r = call(t, "get_live_status", train_no="12951")
    assert r["live_ok"] is False and "failed" in r["error"]
    last = r["last_observation"]
    assert last["observed_at"] and last["station_code"] and last["synthetic"]


def test_fallback_picks_furthest_station_of_latest_poll():
    from datetime import date as d_, datetime as dt
    from db import upsert_observations
    c = connect(":memory:")
    c.execute("INSERT INTO trains VALUES ('X1','X','A','C','rapidapi-irctc')")
    t = dt(2026, 12, 3, 3, 0)
    upsert_observations(c, [("X1", d_(2026, 12, 2), code, i, t, t, i * 5, t, "rapidapi-irctc")
                            for i, code in enumerate(["A", "B", "C"], start=1)])
    r = json.loads(Tools(c, MockProvider(fail=True)).run("get_live_status", {"train_no": "X1"}))
    assert r["last_observation"]["station_code"] == "C" and r["last_observation"]["delay_min"] == 15


def test_live_status_unexpected_exception(con):
    class Boom(MockProvider):
        def get_status(self, *a, **k):
            raise TimeoutError("slow")
    r = call(Tools(con, Boom()), "get_live_status", train_no="12951")
    assert r["live_ok"] is False and "TimeoutError" in r["error"]


def test_delay_summary_matches_analytics(tools, con):
    from analytics.queries import train_summary
    r = call(tools, "get_delay_summary", train_no="12951", last_n=10)
    s = train_summary(con, "12951", last_n=10)
    assert (r["runs"], r["late_runs"]) == (s["runs"], s["late_runs"]) == (10, s["late_runs"])
    assert r["synthetic"] and len(r["by_weekday"]) == 7


def test_not_enough_history_hides_breakdown(tools):
    r = call(tools, "get_delay_summary", train_no="T9", last_n=None)
    assert r["runs"] == 0 and not r["enough_history"] and "by_weekday" not in r
    w = call(tools, "get_worst_stations", train_no="T9", top=3)
    assert not w["enough_history"] and "stations" not in w


def test_worst_stations(tools):
    r = call(tools, "get_worst_stations", train_no="12301", top=2)
    assert len(r["stations"]) == 2 and r["stations"][0]["station_code"] == "DDU"


def test_unknown_train(tools):
    assert "error" in call(tools, "get_delay_summary", train_no="00000", last_n=None)


# ---- chat loop with a fake Gemini client --------------------------------

def _resp(calls=None, text=None):
    parts = [NS(text=text)] if text else []
    return NS(candidates=[NS(content=NS(role="model", parts=parts))],
              function_calls=calls, text=text)


def _call(id_, name, args):
    return NS(id=id_, name=name, args=args)


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.models = NS(generate_content=self._gen)

    def _gen(self, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents)})
        return self.script.pop(0)


def test_chat_loop_runs_tools_and_returns_text(tools):
    fake = FakeClient([
        _resp(calls=[_call("t1", "search_train", {"query": "mumbai rajdhani"}),
                     _call("t2", "get_live_status", {"train_no": "12951"})]),
        _resp(text="It is running (synthetic data)."),
    ])
    agent = ChatAgent(tools, client=fake, model="m")
    assert agent.ask("status of mumbai rajdhani?") == "It is running (synthetic data)."
    results = fake.calls[1]["contents"][-1]
    assert results.role == "user"
    assert [p.function_response.id for p in results.parts] == ["t1", "t2"]
    assert [t["name"] for t in agent.tool_log] == ["search_train", "get_live_status"]


def test_chat_tool_error_is_reported_not_raised(tools):
    fake = FakeClient([_resp(calls=[_call("t1", "no_such_tool", {})]), _resp(text="ok")])
    assert ChatAgent(tools, client=fake, model="m").ask("x") == "ok"
    res = fake.calls[1]["contents"][-1].parts[0].function_response
    assert "error" in res.response


def test_chat_keeps_history_for_followups(tools):
    fake = FakeClient([_resp(text="a"), _resp(text="b")])
    agent = ChatAgent(tools, client=fake, model="m")
    agent.ask("first")
    agent.ask("second")
    assert len(fake.calls[1]["contents"]) == 3


def test_chat_blocked_response(tools):
    fake = FakeClient([NS(candidates=[], function_calls=None, text=None)])
    assert "couldn't" in ChatAgent(tools, client=fake, model="m").ask("x")


def test_get_insights_tool_with_live_cache(con):
    calls = []

    class Counting(MockProvider):
        def get_status(self, *a, **k):
            calls.append(1)
            return super().get_status(*a, **k)

    t = Tools(con, Counting(now=datetime(2026, 2, 1, 12)))
    call(t, "get_live_status", train_no="12301")
    r = call(t, "get_insights", train_no="12301", include_live=True)
    assert len(calls) == 1                     # reused the cached live status
    kinds = [f["kind"] for f in r["facts"]]
    assert kinds[0] == "projection" and r["synthetic"] and r["live_used"]["last_station_code"]
    r2 = call(t, "get_insights", train_no="12301", include_live=False)
    assert "projection" not in [f["kind"] for f in r2["facts"]] and len(calls) == 1


def test_get_insights_live_failure_still_gives_history(con):
    r = call(Tools(con, MockProvider(fail=True)), "get_insights", train_no="12951", include_live=True)
    assert r["live_used"] is None and "live_note" in r and r["facts"][0]["kind"] == "late_rate"


def test_search_by_words_and_station_names(tools):
    names = {m["train_no"] for m in call(tools, "search_train", query="New Delhi Shatabdi")["matches"]}
    assert "12001" in names                                   # BPL -> New Delhi
    names = {m["train_no"] for m in call(tools, "search_train", query="howrah rajdhani")["matches"]}
    assert {"12301", "12302"} <= names


def test_insights_from_user_stated_position(tools):
    r = call(tools, "get_insights", train_no="12951", include_live=False, station="ratlam", delay_min=20)
    assert r["live_used"]["last_station_code"] == "RTM" and r["facts"][0]["kind"] == "projection"
    assert "error" in call(tools, "get_insights", train_no="12951", include_live=False,
                           station="Chennai", delay_min=5)


def test_search_matches_abbreviated_names():
    c = connect(":memory:")
    c.execute("INSERT INTO stations VALUES ('NDLS','NEW DELHI'),('RKMP','RANI KAMLAPATI')")
    c.execute("INSERT INTO trains VALUES ('12002','BHOPAL SHTBDI','NDLS','RKMP','kaggle-etrain')")
    t = Tools(c, MockProvider())
    assert [m["train_no"] for m in call(t, "search_train", query="Bhopal Shatabdi")["matches"]] == ["12002"]

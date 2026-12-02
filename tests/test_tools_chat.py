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


# ---- chat loop with a fake Claude client --------------------------------

def _text(t):
    return NS(type="text", text=t)


def _tool(id_, name, inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})
        return self.script.pop(0)


def test_chat_loop_runs_tools_and_returns_text(tools):
    fake = FakeClient([
        NS(stop_reason="tool_use", content=[_tool("t1", "search_train", {"query": "mumbai rajdhani"}),
                                            _tool("t2", "get_live_status", {"train_no": "12951"})]),
        NS(stop_reason="end_turn", content=[_text("It is running (synthetic data).")]),
    ])
    agent = ChatAgent(tools, client=fake)
    assert agent.ask("status of mumbai rajdhani?") == "It is running (synthetic data)."
    # both tool results returned in ONE user message
    results = fake.calls[1]["messages"][-1]
    assert results["role"] == "user" and [r["tool_use_id"] for r in results["content"]] == ["t1", "t2"]
    assert [t["name"] for t in agent.tool_log] == ["search_train", "get_live_status"]
    assert fake.calls[0]["model"] == "claude-opus-5-5"


def test_chat_tool_error_is_reported_not_raised(tools):
    fake = FakeClient([
        NS(stop_reason="tool_use", content=[_tool("t1", "no_such_tool", {})]),
        NS(stop_reason="end_turn", content=[_text("ok")]),
    ])
    assert ChatAgent(tools, client=fake).ask("x") == "ok"
    res = fake.calls[1]["messages"][-1]["content"][0]
    assert res["is_error"] is True


def test_chat_keeps_history_for_followups(tools):
    fake = FakeClient([
        NS(stop_reason="end_turn", content=[_text("a")]),
        NS(stop_reason="end_turn", content=[_text("b")]),
    ])
    agent = ChatAgent(tools, client=fake)
    agent.ask("first")
    agent.ask("second")
    assert len(fake.calls[1]["messages"]) == 3


def test_chat_refusal(tools):
    fake = FakeClient([NS(stop_reason="refusal", content=[])])
    assert "can't" in ChatAgent(tools, client=fake).ask("x")

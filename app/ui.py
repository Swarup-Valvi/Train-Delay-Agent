"""Streamlit chat UI: run with `streamlit run app/ui.py`."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from analytics.queries import LATE_THRESHOLD, station_delays, train_summary  # noqa: E402
from db import connect  # noqa: E402
from ingest.provider import MockProvider  # noqa: E402

load_dotenv(ROOT / ".env")


# ---- pure helpers (unit-tested) -----------------------------------------

def badge(summary: dict, synthetic: bool) -> tuple[str, str]:
    """Return (text, colour) for the summary badge."""
    tag = " · SYNTHETIC DATA" if synthetic else ""
    if summary["runs"] == 0:
        return f"No observed runs{tag}", "gray"
    if not summary["enough_history"]:
        return f"Not enough history ({summary['runs']} runs){tag}", "gray"
    pct = summary["pct_late"]
    colour = "green" if pct < 25 else "orange" if pct < 50 else "red"
    text = (f"Late in {summary['late_runs']} of last {summary['runs']} observed runs "
            f"({pct:.0f}%) · avg {summary['avg_delay_min']:.0f} min{tag}")
    return text, colour


def chart_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Station rows in route order with a label like '3 KOTA'."""
    out = df.copy()
    out["stop"] = out["seq"].astype(str) + " " + out["station_code"]
    return out


def last_train_from_tools(tool_log: list[dict]) -> str | None:
    for t in reversed(tool_log):
        if no := t["input"].get("train_no"):
            return no
    return None


# ---- app ------------------------------------------------------------------

@st.cache_resource
def get_con():
    return connect()


def get_agent():
    if "agent" not in st.session_state:
        from agent.chat import ChatAgent
        from agent.tools import Tools
        st.session_state.agent = ChatAgent(Tools(get_con(), MockProvider()))
    return st.session_state.agent


def main() -> None:
    st.set_page_config(page_title="Train Delay Agent", page_icon="🚆", layout="wide")
    con = get_con()
    trains = con.execute("SELECT train_no, name, source FROM trains ORDER BY train_no").df()
    if trains.empty:
        st.error("Database is empty. Run `python -m db.seed` first.")
        return

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("train_no", "12951" if "12951" in set(trains.train_no) else trains.train_no[0])

    labels = {r.train_no: f"{r.train_no} {r.name}" for r in trains.itertuples()}
    with st.sidebar:
        st.header("Train")
        options = list(labels)
        st.session_state.train_no = st.selectbox(
            "Show stats for", options, index=options.index(st.session_state.train_no),
            format_func=labels.get)
        st.caption(f"Late = more than {LATE_THRESHOLD} min after schedule at the destination.")
        if (trains.source == "synthetic").any():
            st.warning("Synthetic data: generated for development, not real Indian Railways data.")

    train_no = st.session_state.train_no
    synthetic = trains.set_index("train_no").loc[train_no, "source"] == "synthetic"
    summary = train_summary(con, train_no, last_n=10)
    text, colour = badge(summary, synthetic)

    st.title("🚆 Train Delay Agent")
    st.markdown(f"**{labels[train_no]}** &nbsp; :{colour}-background[{text}]")

    chat_col, chart_col = st.columns([3, 2])
    with chart_col:
        st.subheader("Delay by station")
        df = station_delays(con, train_no)
        if summary["runs"] < 5:
            st.info("Not enough history to chart.")
        else:
            cf = chart_frame(df)
            order = list(cf["stop"])
            base = alt.Chart(cf).encode(x=alt.X("stop:N", sort=order, title=None))
            bars = base.mark_bar().encode(
                y=alt.Y("avg_delay_min:Q", title="Avg delay (min)"),
                tooltip=["station_name", "runs", "late_runs", "pct_late", "avg_delay_min", "avg_added_delay_min"])
            st.altair_chart(bars, use_container_width=True)
            st.caption(f"Average arrival delay at each stop, route order, across all observed runs "
                       f"(n={int(df['runs'].max())}).")

    with chat_col:
        for role, msg in st.session_state.history:
            st.chat_message(role).write(msg)
        if not os.environ.get("GEMINI_API_KEY"):
            st.info("Set GEMINI_API_KEY in .env to enable chat. Stats and chart work without it.")
            return
        if q := st.chat_input("Ask about a train, e.g. 'How often is 12951 late?'"):
            st.chat_message("user").write(q)
            agent = get_agent()
            with st.spinner("Checking..."):
                try:
                    answer = agent.ask(q)
                except Exception as e:
                    answer = f"Sorry, the language model call failed: {type(e).__name__}: {e}"
            st.session_state.history += [("user", q), ("assistant", answer)]
            if (no := last_train_from_tools(agent.tool_log)) and no in labels and no != train_no:
                st.session_state.train_no = no
            st.rerun()


if __name__ == "__main__" or st.runtime.exists():
    main()

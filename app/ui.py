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
from db import session  # noqa: E402
import config  # noqa: E402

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

def get_agent():
    if "agent" not in st.session_state:
        from agent.chat import ChatAgent
        from agent.tools import Tools
        st.session_state.agent = ChatAgent(Tools(session, config.provider()))
    return st.session_state.agent


MOBILE_CSS = """
<style>
/* Keep the badge readable when it wraps */
.badge-row { display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; margin-bottom: .5rem; }
@media (max-width: 640px) {
  .block-container { padding: 1rem .75rem 6rem .75rem !important; }
  h1 { font-size: 1.5rem !important; padding-top: 0 !important; }
  h3 { font-size: 1.1rem !important; }
  [data-testid="stChatMessage"] { padding: .5rem !important; gap: .5rem !important; }
  [data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] { display: none; }
}
</style>
"""


def main() -> None:
    st.set_page_config(page_title="Train Delay Agent", page_icon="🚆", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(MOBILE_CSS, unsafe_allow_html=True)
    # Read what the page needs, then release the file so the poller can write.
    with session() as con:
        trains = con.execute("SELECT train_no, name, source FROM trains ORDER BY train_no").df()
        page = _page_data(con, trains)
    _render(trains, page)


def _page_data(con, trains) -> dict:
    if trains.empty:
        return {}
    no = st.session_state.get("train_no")
    if no not in set(trains.train_no):
        no = "12951" if "12951" in set(trains.train_no) else trains.train_no[0]
        st.session_state.train_no = no
    return {"summary": train_summary(con, no, last_n=10), "stations": station_delays(con, no)}


def _render(trains, page) -> None:
    if trains.empty:
        st.title("🚆 Train Delay Agent")
        if config.is_live():
            st.info("Live mode: no trains tracked yet. Start the poller, e.g. "
                    "`python -m ingest.collect --trains 12951 --interval 3600`.")
        else:
            st.error("Demo database is empty. Run `python -m db.seed` first.")
        return

    st.session_state.setdefault("history", [])
    labels = {r.train_no: f"{r.train_no} {r.name}" for r in trains.itertuples()}
    options = list(labels)

    st.title("🚆 Train Delay Agent")
    # Picker lives in the main area (the sidebar is hidden on phones).
    st.selectbox("Train", options, key="train_no", format_func=labels.get, label_visibility="collapsed")

    train_no = st.session_state.train_no
    synthetic = trains.set_index("train_no").loc[train_no, "source"] == "synthetic"
    summary = page["summary"]
    text, colour = badge(summary, synthetic)
    st.markdown(f":{colour}-background[{text}]")
    note = f"Late = more than {LATE_THRESHOLD} min after schedule at the destination."
    if config.is_live():
        note = ":green[**Live mode**: real running data from RapidAPI (crowd-sourced, may be inaccurate).] " + note
    else:
        note = (":orange[**Demo mode**: synthetic data generated for development, not real Indian Railways data.] "
                + note)
    st.caption(note)

    # Columns sit side by side on desktop and stack (chat first) on phones.
    chat_col, chart_col = st.columns([3, 2], gap="medium")
    with chart_col:
        with st.expander("Delay by station", expanded=True):
            df = page["stations"]
            if summary["runs"] < 5:
                st.info("Not enough history to chart.")
            else:
                cf = chart_frame(df)
                bars = alt.Chart(cf, height=260).mark_bar().encode(
                    x=alt.X("stop:N", sort=list(cf["stop"]), title=None, axis=alt.Axis(labelAngle=-45)),
                    y=alt.Y("avg_delay_min:Q", title="Avg delay (min)"),
                    tooltip=["station_name", "runs", "late_runs", "pct_late", "avg_delay_min", "avg_added_delay_min"])
                st.altair_chart(bars, use_container_width=True)
                st.caption(f"Average arrival delay at each stop, in route order (n={int(df['runs'].max())} runs).")

    with chat_col:
        for role, msg in st.session_state.history:
            st.chat_message(role).write(msg)
        if not st.session_state.history:
            st.caption("Try: *What is the current status of train 12951?* · *How often is it delayed?* · "
                       "*Which stations are delayed most often?* · *Is it worse on certain days?*")

    if not os.environ.get("GEMINI_API_KEY"):
        st.info("Set GEMINI_API_KEY in .env to enable chat. Stats and chart work without it.")
        return
    # Top-level chat_input is pinned to the bottom of the screen, which is what phones need.
    if q := st.chat_input("Ask about a train"):
        with chat_col:
            st.chat_message("user").write(q)
            agent = get_agent()
            with st.spinner("Checking..."):
                try:
                    answer = agent.ask(q)
                except Exception as e:
                    answer = f"Sorry, the language model call failed: {type(e).__name__}: {e}"
        st.session_state.history += [("user", q), ("assistant", answer)]
        if (no := last_train_from_tools(agent.tool_log)) and no in labels and no != train_no:
            st.session_state.pending_train = no
        st.rerun()


def _apply_pending_train() -> None:
    # A widget-bound key can only be changed before the widget is created.
    if no := st.session_state.pop("pending_train", None):
        st.session_state.train_no = no


if __name__ == "__main__" or st.runtime.exists():
    _apply_pending_train()
    main()

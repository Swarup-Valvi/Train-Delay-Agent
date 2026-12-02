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

from analytics.insights import insights  # noqa: E402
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


def fact_lines(facts: list[dict]) -> list[str]:
    """Plain-language lines for the insights panel (same facts the chat model gets)."""
    out = []
    for f in facts:
        k = f["kind"]
        if k == "projection":
            out.append(f"**Expected at destination:** {f['delay_now_min']} min late at {f['station_code']} now; "
                       f"{f['similar_runs']} similar past runs arrived a median of {f['dest_median_min']:.0f} min late "
                       f"(usually {f['dest_p10_min']:.0f}-{f['dest_p90_min']:.0f}).")
        elif k == "how_unusual_today":
            out.append(f"**Today vs usual:** {f['delay_min']} min at {f['station_code']} is later than "
                       f"{f['percentile']:.0f}% of past runs there (n={f['runs']}).")
        elif k == "late_rate":
            out.append(f"**Late rate:** {f['pct_late']:.0f}% of {f['runs']} runs "
                       f"(95% range {f['ci95_low']:.0f}-{f['ci95_high']:.0f}%).")
        elif k == "typical_delay":
            out.append(f"**Typical delay:** median {f['median_min']:.0f} min, middle half "
                       f"{f['p25_min']:.0f}-{f['p75_min']:.0f} min, 1 in 10 runs over {f['p90_min']:.0f} min.")
        elif k == "trend":
            if f.get("testable"):
                txt = (f"getting **{f['direction']}**" if f["significant"] else "no clear change")
                out.append(f"**Trend:** {txt} (last 14 days median {f['recent_median_min']:.0f} min vs "
                           f"{f['baseline_median_min']:.0f} min before; p={f['p_value']}).")
            else:
                out.append(f"**Trend:** can't tell yet ({f.get('reason')}).")
        elif k == "weekday_effect":
            if f.get("significant"):
                out.append(f"**Weekdays:** {f['worst_day']['weekday']} is worst "
                           f"({f['worst_day']['pct_late']:.0f}% late) and {f['best_day']['weekday']} best "
                           f"({f['best_day']['pct_late']:.0f}%); p={f['p_value']}.")
            else:
                why = f.get("reason") or f"p={f.get('p_value')}"
                out.append(f"**Weekdays:** no clear pattern ({why}).")
    return out


def last_train_from_tools(tool_log: list[dict]) -> str | None:
    for t in reversed(tool_log):
        if no := t["input"].get("train_no"):
            return no
    return None


# ---- app ------------------------------------------------------------------

MODE_LABELS = {"Demo": "demo", "Live": "live"}


def get_agent(m: str, path: str):
    key = f"agent_{m}"
    if key not in st.session_state:
        from agent.chat import ChatAgent
        from agent.tools import Tools
        st.session_state[key] = ChatAgent(Tools(lambda: session(path), config.provider(m)))
    return st.session_state[key]


@st.cache_resource
def get_auto_poller(path: str):
    from ingest.collect import AutoPoller
    return AutoPoller(path, config.provider("live"), interval_s=3600)


def ensure_demo_data(path: str) -> None:
    """Build the synthetic demo database the first time it's needed."""
    with session(path) as con:
        if con.execute("SELECT count(*) FROM trains").fetchall()[0][0]:
            return
        from db.seed import generate
        with st.spinner("First run: generating the synthetic demo data (a few seconds)..."):
            generate(con)


def describe_poll(res: dict) -> str:
    """One line per train for a poll result."""
    parts = []
    for no, v in res.items():
        if isinstance(v, int):
            parts.append(f"{no}: {v} station(s) updated" if v else f"{no}: tracked, no stations reached yet")
        else:
            parts.append(f"{no}: {v}")
    return " · ".join(parts) or "Nothing to update."


def key_form(env_key: str, label: str, help_text: str) -> None:
    with st.form(f"form_{env_key}", clear_on_submit=True):
        val = st.text_input(label, type="password", help=help_text)
        if st.form_submit_button("Save key") and val.strip():
            config.save_env(env_key, val.strip())
            st.success("Saved to .env on this computer (it's gitignored, never committed).")
            st.rerun()


def live_panel(path: str, has_trains: bool) -> None:
    from ingest.collect import poll_db

    has_key = bool(os.environ.get("RAPIDAPI_KEY"))
    with st.expander("Live tracking", expanded=not (has_key and has_trains)):
        if not has_key:
            st.write("Live mode needs a RapidAPI key for the IRCTC API (host `irctc1.p.rapidapi.com`).")
            key_form("RAPIDAPI_KEY", "RapidAPI key", "From the API's playground: the X-RapidAPI-Key value.")
            return

        with st.form("track", clear_on_submit=True, border=False):
            c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
            no = c1.text_input("Track a train", placeholder="Train number, e.g. 12951")
            go = c2.form_submit_button("Track & fetch", use_container_width=True)
        if go:
            no = no.strip()
            if not (no.isdigit() and len(no) == 5):
                st.error("Enter a 5-digit train number.")
            else:
                with st.spinner(f"Fetching {no}..."):
                    res = poll_db(path, config.provider("live"), [no])
                st.session_state.live_msg = describe_poll(res)
                if isinstance(res.get(no), int):
                    st.session_state.pending_train = no
                st.rerun()

        if has_trains:
            c1, c2 = st.columns(2, vertical_alignment="center")
            if c1.button("Refresh all now", use_container_width=True,
                         help="Uses 1-2 API requests per tracked train."):
                with st.spinner("Fetching all tracked trains..."):
                    st.session_state.live_msg = describe_poll(poll_db(path, config.provider("live")))
                st.rerun()
            poller = get_auto_poller(path)
            auto = c2.toggle("Auto-update hourly", value=poller.running,
                             help="Polls every tracked train once an hour while this app is running.")
            if auto and not poller.running:
                poller.start()
            elif not auto and poller.running:
                poller.stop()
            if poller.last_run:
                st.caption(f"Last auto-update {poller.last_run:%d %b %H:%M}: {describe_poll(poller.last_result)}")
        if msg := st.session_state.pop("live_msg", None):
            st.info(msg)

        with st.form("import_hist", border=False):
            st.markdown("**Historical data** (real, from Kaggle)")
            c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
            src = c1.text_input("Downloaded Kaggle zip or folder",
                                placeholder="e.g. ~/Downloads/archive.zip",
                                help="Indian Railways Delay Dataset (rxydenxd) on kaggle.com, about 1 GB.")
            go_imp = c2.form_submit_button("Import", use_container_width=True)
        if go_imp and src.strip():
            from ingest.kaggle_import import ImportFormatError, import_history
            try:
                with st.spinner("Importing historical data (large file, can take a few minutes)..."):
                    with session(path) as con:
                        res = import_history(con, Path(src.strip()).expanduser(), config.ROOT / "data" / "raw" / "kaggle")
                st.session_state.live_msg = (f"Imported {res['observations_added']:,} station records "
                                             f"for {res['trains']:,} trains.")
            except (ImportFormatError, OSError) as e:
                st.session_state.live_msg = f"Import failed: {e}"
            st.rerun()
        st.caption("History builds up as runs are fetched. A train needs 5 completed runs before its stats show. "
                   "Free RapidAPI plans have small request limits.")


MOBILE_CSS = """
<style>
@media (max-width: 640px) {
  .block-container { padding: 3.75rem .75rem 6rem .75rem !important; }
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

    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.title("🚆 Train Delay Agent")
    if "mode_label" not in st.session_state:
        st.session_state.mode_label = "Live" if config.is_live() else "Demo"
    with c2:
        st.segmented_control("Data", list(MODE_LABELS), key="mode_label", label_visibility="collapsed")
    label = st.session_state.mode_label or st.session_state.get("last_mode_label", "Demo")
    st.session_state.last_mode_label = label
    m = MODE_LABELS[label]
    path = config.db_path(m)

    if m == "demo":
        st.caption(":orange[**Demo**: synthetic data generated for development, not real Indian Railways data.]")
        ensure_demo_data(path)
    else:
        st.caption(":green[**Live**: real running data from RapidAPI (crowd-sourced, may be inaccurate).]")

    # Read what the page needs, then release the file so the poller can write.
    with session(path) as con:
        trains = con.execute("SELECT train_no, name, source FROM trains ORDER BY train_no").df()
        page = _page_data(con, trains, m)

    if m == "live":
        live_panel(path, has_trains=not trains.empty)
    if trains.empty:
        if m == "live" and os.environ.get("RAPIDAPI_KEY"):
            st.info("No trains tracked yet. Add one above.")
        return
    _render(trains, page, m, path)


def _page_data(con, trains, m: str) -> dict:
    if trains.empty:
        return {}
    key = f"train_no_{m}"
    no = st.session_state.get(key)
    if no not in set(trains.train_no):
        no = "12951" if "12951" in set(trains.train_no) else trains.train_no[0]
        st.session_state[key] = no
    return {"summary": train_summary(con, no, last_n=10), "stations": station_delays(con, no),
            "insights": insights(con, no)}


def _render(trains, page, m: str, path: str) -> None:
    hist_key = f"history_{m}"
    st.session_state.setdefault(hist_key, [])
    history = st.session_state[hist_key]
    labels = {r.train_no: f"{r.train_no} {r.name}" for r in trains.itertuples()}
    train_key = f"train_no_{m}"

    # Picker lives in the main area (the sidebar is hidden on phones).
    st.selectbox("Train", list(labels), key=train_key, format_func=labels.get, label_visibility="collapsed")
    train_no = st.session_state[train_key]
    synthetic = trains.set_index("train_no").loc[train_no, "source"] == "synthetic"
    summary = page["summary"]
    text, colour = badge(summary, synthetic)
    st.markdown(f":{colour}-background[{text}]")
    st.caption(f"Late = more than {LATE_THRESHOLD} min after schedule at the destination.")

    # Columns sit side by side on desktop and stack (chat first) on phones.
    chat_col, chart_col = st.columns([3, 2], gap="medium")
    with chart_col:
        with st.expander("Delay by station", expanded=True):
            df = page["stations"]
            if summary["runs"] < 5:
                st.info(f"Not enough history to chart ({summary['runs']} completed run(s), need 5).")
            else:
                cf = chart_frame(df)
                bars = alt.Chart(cf, height=260).mark_bar().encode(
                    x=alt.X("stop:N", sort=list(cf["stop"]), title=None, axis=alt.Axis(labelAngle=-45)),
                    y=alt.Y("avg_delay_min:Q", title="Avg delay (min)"),
                    tooltip=["station_name", "runs", "late_runs", "pct_late", "avg_delay_min", "avg_added_delay_min"])
                st.altair_chart(bars, use_container_width=True)
                st.caption(f"Average arrival delay at each stop, in route order (n={int(df['runs'].max())} runs).")
        ins = page["insights"]
        if ins["enough_history"]:
            with st.expander("Insights", expanded=False):
                for line in fact_lines(ins["facts"]):
                    st.markdown(f"- {line}")
                st.caption("Patterns are only called real when a significance test passes (p < 0.05). "
                           "Ask the chat while a train is running to get the expected arrival delay.")

    with chat_col:
        for role, msg in history:
            st.chat_message(role).write(msg)
        if not history:
            st.caption(f"Try: *What is the current status of train {train_no}?* · *How often is it delayed?* · "
                       "*Which stations are delayed most often?* · *Is it worse on certain days?*")
        if not os.environ.get("GEMINI_API_KEY"):
            st.write("Add a Gemini API key to enable chat. Stats and chart work without it.")
            key_form("GEMINI_API_KEY", "Gemini API key", "From Google AI Studio.")
            return

    # Top-level chat_input is pinned to the bottom of the screen, which is what phones need.
    if q := st.chat_input("Ask about a train"):
        with chat_col:
            st.chat_message("user").write(q)
            agent = get_agent(m, path)
            with st.spinner("Checking..."):
                try:
                    answer = agent.ask(q)
                except Exception as e:
                    answer = f"Sorry, the language model call failed: {type(e).__name__}: {e}"
        history += [("user", q), ("assistant", answer)]
        if (no := last_train_from_tools(agent.tool_log)) and no in labels and no != train_no:
            st.session_state.pending_train = no
        st.rerun()


def _apply_pending_train() -> None:
    # A widget-bound key can only be changed before the widget is created.
    if no := st.session_state.pop("pending_train", None):
        m = MODE_LABELS.get(st.session_state.get("mode_label") or st.session_state.get("last_mode_label", "Demo"),
                            "demo")
        st.session_state[f"train_no_{m}"] = no


if __name__ == "__main__" or st.runtime.exists():
    _apply_pending_train()
    main()

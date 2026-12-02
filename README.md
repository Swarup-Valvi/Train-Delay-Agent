# Train Delay Agent (Indian Railways)

A chatbot that answers train delay questions in two layers:

1. **Live status**: where the train is now and how late it is.
2. **Historical context**: how often it runs late, its average delay, which stations add the most delay, and whether some weekdays are worse than others.

A language model (Google Gemini) understands the question and writes the answer. **Every number comes from SQL or the live API, never from the model.** The model can only call four tools and phrase what they return.

## Architecture

```mermaid
flowchart LR
    U([User]) <--> UI["Streamlit UI<br/>app/ui.py<br/>badge + station chart"]
    UI <--> AG["Chat loop<br/>agent/chat.py"]
    AG <-->|function calls| LLM[(Gemini)]
    AG --> T["Tools<br/>agent/tools.py"]
    T -->|search, summary,<br/>worst stations| Q["Analytics SQL<br/>analytics/queries.py"]
    T -->|live status| P{{"LiveStatusProvider<br/>ingest/provider.py"}}
    Q --> DB[("DuckDB<br/>trains · stations · observations")]
    UI -->|badge, chart| Q
    P --> M["MockProvider<br/>(demo, synthetic)"]
    P --> R["RapidApiIrctcProvider<br/>(live, real)"]
    R <--> API[(RapidAPI IRCTC)]
    C["Poller<br/>ingest/collect.py"] --> P
    C -->|upsert station rows| DB
    S["Synthetic generator<br/>db/seed.py"] -->|demo only| DB
```

How a question flows:
1. The user asks something in the Streamlit chat.
2. Gemini picks a tool.
3. The tool runs SQL or calls the live provider and returns JSON.
4. Gemini phrases the answer from that JSON.

Separately, the poller fetches live status on a schedule and stores one row per train, run and station. Later polls update the same row. Those rows build up the history.

## Demo mode and live mode

Real and synthetic data are never stored together. `DATA_MODE` in `.env` picks one of two separate databases:

| | `DATA_MODE=demo` (default) | `DATA_MODE=live` |
|---|---|---|
| Database | `data/demo.duckdb` | `data/live.duckdb` |
| History | 20 trains × 60 days, synthetic | whatever the poller has collected |
| Live status | `MockProvider` (synthetic) | RapidAPI IRCTC (real) |
| UI label | orange "Demo mode: synthetic data" | green "Live mode" |

The code also refuses to mix them. Seeding synthetic data in live mode, or writing real data into a database that holds synthetic trains (or the other way round), raises `DataMixError`.

## Quick start

Requires Python 3.11+ (tested on 3.12).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # then put your keys in .env (never in .env.example)
```

`.env` settings:

| Variable | Needed for | Notes |
|---|---|---|
| `GEMINI_API_KEY` | chat | From Google AI Studio. Without it, the stats and chart still work. |
| `GEMINI_MODEL` | chat | Default `gemini-3.5-flash-lite` |
| `DATA_MODE` | everything | `demo` or `live` |
| `RAPIDAPI_KEY` | live mode | Subscribe to the IRCTC API whose host is `irctc1.p.rapidapi.com` |
| `LATE_THRESHOLD_MIN` | stats | Default 15 |

`.env` is in `.gitignore`. `.env.example` is committed, so keep it free of real keys.

### Demo mode

```bash
.venv/bin/python -m db.seed               # builds data/demo.duckdb
.venv/bin/streamlit run app/ui.py         # opens http://localhost:8501
```

### Live mode

```bash
# in .env: DATA_MODE=live and RAPIDAPI_KEY=...
.venv/bin/python -m ingest.collect --trains 12951 12301 --interval 3600   # leave running
.venv/bin/streamlit run app/ui.py
```

The poller and the UI can run at the same time. Both open the database briefly and retry if the other one has it.

A terminal chat (`python -m agent.chat`) is also available.

## Demo questions

These answers come from demo mode (synthetic data). Exact numbers depend on the seed and the date.

> **What is the current status of train 12951?**
> Train 12951 has reached BRC with a delay of 10 minutes. *(Synthetic data.)*

> **How often is it delayed?**
> Late in 37 of the last 54 observed runs (68.5%), average delay 23.8 minutes.

> **Which stations on this route are delayed most often?**
> Ranked by average delay added at each stop, with % of runs late there. On 12301 Howrah Rajdhani: DDU adds 17.0 min (late in 46 of 55 runs), CNB 11.7 min, GAYA 3.3 min.

> **Is it worse on certain days?**
> A Monday-to-Sunday breakdown, each day with its own run count. In the synthetic data, Saturdays are worst (late in 6 of 7 runs, average 36.6 min).

Follow-up questions ("how often is *it* delayed?") refer to the last train discussed. You can also give a name instead of a number ("Howrah Rajdhani").

## Rules the system enforces

| Rule | Where |
|---|---|
| "Late" = arrival delay **over** 15 min (exactly 15 is on time), configurable | `analytics/queries.py` |
| Train-level stats use the delay at the **final destination**, one value per run. Runs that haven't arrived are left out. | `_FINAL_RUNS` in `analytics/queries.py` |
| Every stat carries its sample size ("late in 7 of last 10 observed runs") | `train_summary()` |
| Under 5 runs: "not enough history", no percentages | `MIN_RUNS`, and the tools leave out breakdowns |
| Synthetic data is labelled in the data (`source`) and the UI | `db/seed.py`, `app/ui.py` |
| If the live source fails, say so and show the last observation with its time | `Tools.get_live_status` |
| No claims about delay causes | system prompt: the data has no cause field |
| API keys only in `.env` | `.gitignore` |

## Data model

```
trains(train_no PK, name, origin, destination, source)
stations(station_code PK, name)
observations(train_no, run_date, station_code, seq, sched_arr, actual_arr,
             delay_min, observed_at, source)
  UNIQUE (train_no, run_date, station_code)   -- later polls update the row
```

`run_date` is the date the run left its origin. `source` is `synthetic`, `mock (synthetic)` or `rapidapi-irctc`.

## Project layout

```
config.py              DATA_MODE → database path + provider
db/schema.sql          tables
db/__init__.py         connect (with lock retry), upsert, mixing guard
db/seed.py             seeded synthetic generator (demo)
analytics/queries.py   train_summary, station_delays, worst_stations, day_time_pattern
agent/tools.py         search_train, get_live_status, get_delay_summary, get_worst_stations
agent/chat.py          Gemini function-calling loop
ingest/provider.py     LiveStatusProvider interface, MockProvider
ingest/rapidapi.py     RapidAPI IRCTC adapter
ingest/collect.py      poller
app/ui.py              Streamlit chat, badge, station chart (works on phones)
tests/                 pytest
```

## Tests

```bash
.venv/bin/pytest -q
```

The suite has 49 tests:
- **Analytics:** checked against a small dataset with the expected values worked out by hand.
- **Tools:** including the fallback when the live source fails.
- **Chat loop:** run with a fake Gemini client.
- **RapidAPI parser:** tested on trimmed copies of real responses.
- **Poller:** later polls update rows, and one failing train doesn't stop the others.
- **Mixing guards:** real and synthetic data can't be mixed.
- **Shared database:** two processes using the file at once.
- **UI:** a check that the app loads without an API key.

The tests make no network calls.

## Limitations

- **Live data is crowd-sourced.** The RapidAPI IRCTC API says its running status "may vary". Treat it as a good guide, not the official record.
- **Request limits.** Free RapidAPI plans allow few requests. Polling 20 trains every 10 minutes is about 2,900 requests a day. Track a few trains hourly instead. Each live-status chat question uses 1 request, or 2 when today's run hasn't started and yesterday's run is checked.
- **History only builds up while the poller runs.** Live mode starts with no history. Runs the poller missed are simply absent, and a run counts only once it has reached its destination.
- **Synthetic patterns are planted.** The weekend effect and the busy junctions (DDU, CNB, PNBE, NGP, BZA) in demo mode were put there by the generator. They say nothing about real trains.
- **The time-of-day pattern is weak.** Each train runs to one fixed timetable, so the by-hour breakdown only says something if a schedule changes.
- **"Worst stations" means delay added at each stop**, not raw delay, which would always be highest near the end of a route.
- **No causes.** The data says how late, never why.
- **The model can still word things badly.** The numbers come from tools, but the wording is Gemini's. The tool descriptions and system prompt steer it, and there are no automated checks of its answers.
- **Single-user setup.** DuckDB allows one process to use the file at a time. That's fine for one UI plus one poller, but not a multi-user deployment.
- **Diverted and cancelled runs** aren't modelled specially.

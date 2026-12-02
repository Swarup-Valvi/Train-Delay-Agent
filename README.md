# Train Delay Agent (Indian Railways)

A chatbot that answers train delay questions in two layers:

1. **Live status**: where the train is now and how late it is.
2. **Historical context**: how often it runs late, its average delay, which stations add the most delay, and whether some weekdays are worse than others.

A language model (Google Gemini) understands the question and writes the answer. **Every number comes from SQL or the live API, never from the model.** The model can only call four tools and phrase what they return.

## Screenshots

These come from a full run of the app on 3 Dec 2026, using real Gemini and RapidAPI calls. All images are in [`demo/`](demo/).

### Demo mode (synthetic data)

| | |
|---|---|
| ![Home](demo/01-demo-home.png) **Home**: Demo/Live switch, summary badge, station chart | ![Live status](demo/02-demo-live-status.png) **"What is the current status of train 12951?"** |
| ![How often](demo/03-demo-how-often.png) **"How often is it delayed?"**, with sample size | ![Worst stations](demo/04-demo-worst-stations.png) **"Which stations on this route are delayed most often?"** |
| ![Weekdays](demo/05-demo-weekdays.png) **"Is it worse on certain days?"** | ![Search by name](demo/06-demo-search-by-name.png) **Search by name**: "Which stations delay the Howrah Rajdhani most?" |

### Live mode (real data)

| | |
|---|---|
| ![Track](demo/07-live-track-train.png) **Track & fetch** 12301: 7 real stations stored | ![Rate limit](demo/08-live-refresh-all.png) **Refresh all** after the free RapidAPI quota ran out: a clear HTTP 429 message |
| ![Fallback](demo/09-live-source-failed.png) **Live source failed**: the chat says so and gives the last stored observation and its time; under 5 runs it says there isn't enough history | |

### Live mode with a year of real history (Kaggle import)

| | |
|---|---|
| ![Insights](demo/13-live-real-history-insights.png) **12951 on 365 real runs**: late 21% (95% range 18–26%), median 3 min, 1 in 10 runs over 41 min; no significant trend or weekday pattern | ![Projection](demo/14-live-projection-chat.png) **"20 min late at Ratlam, when will it reach New Delhi?"**: 132 similar past runs, median 2 min late (usually −7 to +60) |

### On a phone

| | | |
|---|---|---|
| ![Mobile demo](demo/10-mobile-demo.png) | ![Mobile chat](demo/11-mobile-chat.png) | ![Mobile live](demo/12-mobile-live.png) |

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

A **Demo / Live switch** at the top of the app picks the data source. Real and synthetic data are never stored together; each mode has its own database:

| | Demo | Live |
|---|---|---|
| Database | `data/demo.duckdb` | `data/live.duckdb` |
| History | 20 trains × 60 days, synthetic | whatever has been fetched so far |
| Live status | `MockProvider` (synthetic) | RapidAPI IRCTC (real) |
| Label | orange "Demo: synthetic data" | green "Live" |

The code also refuses to mix them. Seeding synthetic data into the live database, or writing real data into the demo database (or the other way round), raises `DataMixError`.

## Quick start

Requires Python 3.11+ (tested on 3.12).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app/ui.py      # opens http://localhost:8501
```

Everything else happens in the app:

- **Demo** works straight away. The synthetic database is built automatically the first time.
- **Chat** asks for a Gemini API key (from Google AI Studio) the first time. The stats and chart work without one.
- **Live** asks for a RapidAPI key the first time. Use the IRCTC API whose host is `irctc1.p.rapidapi.com`, and copy its `X-RapidAPI-Key`. Then open **Live tracking** to:
  - **Track & fetch**: start tracking a train number and fetch its status now;
  - **Refresh all now**: fetch every tracked train once;
  - **Auto-update hourly**: poll the tracked trains in the background while the app runs.

Keys entered in the app are saved to `.env` on your computer. `.env` is gitignored, so they're never committed. You can also edit `.env` directly; `.env.example` lists the settings: `GEMINI_API_KEY`, `GEMINI_MODEL`, `RAPIDAPI_KEY`, `LATE_THRESHOLD_MIN`, and `DATA_MODE` (the mode the app opens in, and the mode the command-line tools use).

### Command line (optional)

```bash
.venv/bin/python -m db.seed                                      # rebuild the demo database
DATA_MODE=live .venv/bin/python -m ingest.collect --trains 12951 --interval 3600   # poller without the UI
.venv/bin/python -m agent.chat                                   # terminal chat
```

The command-line poller and the app can run at the same time. Both open the database briefly and retry if the other one has it.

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

## Insights: statistics before the model

Instead of handing the model raw numbers to interpret, [`analytics/insights.py`](analytics/insights.py) works out the insights with standard statistics. Each one comes with its sample size and how much it can be trusted. The `get_insights` tool hands the model a ranked list of these facts, and the UI shows the same list in an **Insights** panel.

| Insight | Method | Example |
|---|---|---|
| Expected delay at destination | Past runs that were about this late at the current stop (±10 min, widened to ±20 if needed); median and 10th–90th percentile of their arrival delay | "14 min late at GAYA; on 38 similar past runs it reached New Delhi a median of 47.5 min late (usually 27–64)" |
| How unusual today is | Percentile of today's delay among past delays at that stop | "later than 85% of past runs there" |
| Late rate with uncertainty | Wilson 95% confidence interval | "late 92.7% (95% range 82.7–97.1%)" |
| Typical vs worst case | Median, middle half, 90th percentile | "median 23 min, 1 in 10 runs over 45 min" |
| Trend | Last 14 days vs the 30 before them, Mann-Whitney U test | "no clear change" unless p < 0.05 |
| Weekday pattern | Chi-square test, flagged unreliable when expected counts are under 5 | "no reliable weekday pattern" |

A pattern is only called real when its test passes at p < 0.05. Otherwise the model is told to say there's no clear pattern. Every method is tested against values worked out by hand ([`tests/test_insights.py`](tests/test_insights.py)).

## Real historical data (Kaggle)

Live mode can be backed by a year of real history: the [Indian Railways Delay Dataset](https://www.kaggle.com/datasets/rxydenxd/indian-railways-delay-dataset) on Kaggle.
- **Size:** about 38 million station-level delay records, about 1 GB.
- **Period:** 8 Feb 2025 to 7 Feb 2026.
- **Origin:** scraped from etrain.info, which mirrors NTES.

To import it:
1. Download the zip from Kaggle. You need a free account.
2. In the app, switch to **Live**, open **Live tracking**, paste the zip's path under **Historical data**, and press **Import**. Or use the command line:
   ```bash
   .venv/bin/python -m ingest.kaggle_import --inspect ~/Downloads/archive.zip   # check the files first
   .venv/bin/python -m ingest.kaggle_import ~/Downloads/archive.zip             # import (or add --trains 12951 12301)
   ```

Tested on the real files: 36.5 million station records for 8,671 trains imported in about a minute, giving a 3.4 GB database. Each insight query takes 0.1–0.2 s.

The import has these safeguards:
- It checks the column layout before writing anything.
- It drops delays outside −120 to 1440 minutes as scraping errors.
- It restores leading zeros on train numbers.
- Rows are tagged `source='kaggle-etrain'` and stored in the live database, alongside RapidAPI live data, since both are real.

The raw files stay in `data/`, which is gitignored. No licence is stated for the dataset, so it isn't redistributed here.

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
analytics/insights.py  statistics: distribution, Wilson CI, chi-square weekdays, trend test, projection
agent/tools.py         search_train, get_live_status, get_delay_summary, get_worst_stations, get_insights
agent/chat.py          Gemini function-calling loop
ingest/provider.py     LiveStatusProvider interface, MockProvider
ingest/rapidapi.py     RapidAPI IRCTC adapter
ingest/kaggle_import.py  historical import from the Kaggle dataset
ingest/collect.py      poller (CLI) and AutoPoller (background, used by the UI)
app/ui.py              Streamlit: Demo/Live switch, live tracking, chat, badge, station chart (works on phones)
tests/                 pytest
```

## Tests

```bash
.venv/bin/pytest -q
```

The suite has 77 tests:
- **Analytics:** checked against a small dataset with the expected values worked out by hand.
- **Tools:** including the fallback when the live source fails.
- **Chat loop:** run with a fake Gemini client.
- **RapidAPI parser:** tested on trimmed copies of real responses.
- **Poller:** later polls update rows, and one failing train doesn't stop the others.
- **Insights:** each statistic checked against values worked out by hand.
- **Kaggle importer:** run on a small zip in the dataset's documented format.
- **Mixing guards:** real and synthetic data can't be mixed.
- **Shared database:** two processes using the file at once.
- **UI:** demo builds its own data, live mode asks for a key, and tracking a train works.

The tests make no network calls.

## Limitations

- **Live data is crowd-sourced.** The RapidAPI IRCTC API says its running status "may vary". Treat it as a good guide, not the official record.
- **Request limits.** Free RapidAPI plans allow few requests. The final test used up the free quota within about 10 requests (see screenshot 08). Polling 20 trains every 10 minutes is about 2,900 requests a day. Track a few trains hourly instead. Each live-status chat question uses 1 request, or 2 when today's run hasn't started and yesterday's run is checked.
- **History only builds up while fetching runs.** Live mode starts with no history. Auto-update only runs while the app is open, so for unattended collection use the command-line poller. Missed runs are simply absent, and a run counts only once it has reached its destination.
- **Synthetic patterns are planted.** The weekend effect and the busy junctions (DDU, CNB, PNBE, NGP, BZA) in demo mode were put there by the generator. They say nothing about real trains.
- **The time-of-day pattern is weak.** Each train runs to one fixed timetable, so the by-hour breakdown only says something if a schedule changes.
- **"Worst stations" means delay added at each stop**, not raw delay, which would always be highest near the end of a route.
- **Timetables have slack.** Some trains, such as the 12002 Shatabdi, run 15–20 min behind schedule at stops along the way and still arrive almost on time, because the timetable has time to spare before the destination. % late at an intermediate stop can therefore look high. Train-level stats use the destination, as the rules require.
- **Historical data is scraped.** The Kaggle dataset comes from etrain.info, not from the railway operator, and it ends in Feb 2026, so live polling is what keeps history current.
- **Small samples give wide ranges.** With little history the confidence ranges are wide and patterns rarely pass their tests. That is deliberate: it stops the bot overstating thin data.
- **No causes.** The data says how late, never why.
- **The model can still word things badly.** The numbers come from tools, but the wording is Gemini's. The tool descriptions and system prompt steer it, and there are no automated checks of its answers.
- **Single-user setup.** DuckDB allows one process to use the file at a time. That's fine for one UI plus one poller, but not a multi-user deployment.
- **Diverted and cancelled runs** aren't modelled specially.

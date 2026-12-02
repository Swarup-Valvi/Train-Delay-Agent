"""Import real historical delays from the Kaggle "Indian Railways Delay Dataset"
(https://www.kaggle.com/datasets/rxydenxd/indian-railways-delay-dataset;
scraped from etrain.info, an NTES mirror; 8 Feb 2025 - 7 Feb 2026).

Download the dataset zip from Kaggle (needs a free account), then:

    python -m ingest.kaggle_import --inspect ~/Downloads/archive.zip   # look at the files
    python -m ingest.kaggle_import ~/Downloads/archive.zip              # import everything
    python -m ingest.kaggle_import ~/Downloads/archive.zip --trains 12951 12301

Rows go into the live database (real data) with source='kaggle-etrain'.
Expected files (as documented by projects that use the dataset; verified by
check_columns() before anything is written):
    combined_delay.csv       date, train_no, station_no, station_name, delay
    combined_schedule.csv    train_no, station_no, station_name, ... arrival time
    train_details.csv        train_no, train_name, ...
    station_full_names.csv   station_name, station_full_name, ...
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import duckdb

SOURCE = "kaggle-etrain"
DELAY_RANGE = (-120, 1440)  # minutes; values outside are treated as scraping errors

REQUIRED = {
    "combined_delay.csv": {"date", "train_no", "station_no", "station_name", "delay"},
    "combined_schedule.csv": {"train_no", "station_no", "station_name"},
    "train_details.csv": {"train_no", "train_name"},
}
OPTIONAL = {"station_full_names.csv": {"station_name", "station_full_name"}}


class ImportFormatError(RuntimeError):
    pass


def locate(src: Path, workdir: Path) -> dict[str, Path]:
    """Find the CSVs in a folder or zip (zip is extracted to workdir)."""
    src = Path(src).expanduser()
    if src.is_file() and zipfile.is_zipfile(src):
        workdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src) as z:
            for m in z.namelist():
                if m.lower().endswith(".csv"):
                    target = workdir / Path(m).name
                    if not target.exists():
                        with z.open(m) as fsrc, open(target, "wb") as fdst:
                            while chunk := fsrc.read(1 << 22):
                                fdst.write(chunk)
        src = workdir
    if not src.is_dir():
        raise ImportFormatError(f"{src} is not a folder or a zip file")
    found = {p.name.lower(): p for p in src.rglob("*.csv")}
    missing = [f for f in REQUIRED if f not in found]
    if missing:
        raise ImportFormatError(f"missing files: {missing}. Found: {sorted(found)}")
    return {f: found[f] for f in [*REQUIRED, *OPTIONAL] if f in found}


def _cols(con, path: Path) -> list[str]:
    return [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{path}', sample_size=20000)").fetchall()]


def check_columns(con, files: dict[str, Path]) -> dict[str, list[str]]:
    cols = {f: _cols(con, p) for f, p in files.items()}
    for f, need in {**REQUIRED, **OPTIONAL}.items():
        if f in cols and not need <= set(cols[f]):
            raise ImportFormatError(f"{f}: expected columns {sorted(need)}, found {cols[f]}. "
                                    "Run with --inspect and adjust ingest/kaggle_import.py.")
    return cols


def _time_expr(cols: list[str], kind: str) -> str | None:
    """Minutes after the run's start-day midnight for '<kind>_time' (+ '<kind>_day', 1 = start day)."""
    t = next((c for c in cols if re.fullmatch(rf"(sch(eduled)?_)?{kind}(_time)?", c)), None)
    d = next((c for c in cols if c == f"{kind}_day"), None)
    if t is None:
        return None
    hhmm = (f"TRY_CAST(split_part(CAST({t} AS VARCHAR), ':', 1) AS INTEGER) * 60 + "
            f"TRY_CAST(split_part(CAST({t} AS VARCHAR), ':', 2) AS INTEGER)")
    day = f"(COALESCE(TRY_CAST({d} AS INTEGER), 1) - 1) * 1440 + " if d else ""
    return f"({day}{hhmm})"


def _arrival_expr(cols: list[str]) -> str:
    """Scheduled arrival in minutes after start-day midnight; the origin has no
    arrival, so fall back to its departure time. NULL if neither is known."""
    parts = [e for e in (_time_expr(cols, "arrival"), _time_expr(cols, "departure")) if e]
    if not parts:
        return "NULL"
    return parts[0] if len(parts) == 1 else f"COALESCE({', '.join(parts)})"


def inspect(src: Path, workdir: Path) -> None:
    con = duckdb.connect()
    files = locate(src, workdir)
    for f, p in files.items():
        print(f"\n== {f} ({p.stat().st_size / 1e6:.0f} MB)")
        print(con.execute(f"SELECT * FROM read_csv_auto('{p}') LIMIT 5").df().to_string())


def import_history(con: duckdb.DuckDBPyConnection, src: Path, workdir: Path,
                   trains: list[str] | None = None) -> dict[str, int]:
    """Load the dataset into `con` (a live/real database). Returns row counts."""
    from db import check_kind

    check_kind(con, synthetic=False)
    files = locate(src, workdir)
    cols = check_columns(con, files)
    delay, sched, det = (files[f] for f in ("combined_delay.csv", "combined_schedule.csv", "train_details.csv"))
    tfilter = ""
    params: list = []
    if trains:
        tfilter = "WHERE CAST(train_no AS VARCHAR) IN (SELECT unnest(?))"
        params = [[str(t) for t in trains]]
    arr = _arrival_expr(cols["combined_schedule.csv"])

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE k_sched AS
        SELECT lpad(CAST(train_no AS VARCHAR), 5, '0') AS train_no,
               CAST(station_no AS INTEGER) AS seq,
               upper(trim(CAST(station_name AS VARCHAR))) AS station_code,
               {arr} AS arr_min
        FROM read_csv_auto('{sched}', sample_size=-1) {tfilter}
    """, params)

    # Trains: name from train_details, origin/destination from the timetable.
    con.execute(f"""
        INSERT INTO trains
        SELECT s.train_no, COALESCE(any_value(d.train_name), s.train_no),
               arg_min(s.station_code, s.seq), arg_max(s.station_code, s.seq), '{SOURCE}'
        FROM k_sched s
        LEFT JOIN (SELECT lpad(CAST(train_no AS VARCHAR), 5, '0') AS train_no, train_name
                   FROM read_csv_auto('{det}')) d USING (train_no)
        GROUP BY s.train_no
        ON CONFLICT DO NOTHING
    """)
    if "station_full_names.csv" in files:
        con.execute(f"""
            INSERT INTO stations
            SELECT DISTINCT upper(trim(station_name)), any_value(station_full_name)
            FROM read_csv_auto('{files["station_full_names.csv"]}') GROUP BY 1
            ON CONFLICT DO UPDATE SET name = excluded.name
            WHERE stations.name = stations.station_code   -- replace code-only placeholders
        """)
    con.execute("INSERT INTO stations SELECT DISTINCT station_code, station_code FROM k_sched ON CONFLICT DO NOTHING")

    before = con.execute("SELECT count(*) FROM observations").fetchall()[0][0]
    con.execute(f"""
        INSERT INTO observations
        SELECT k.train_no, k.run_date, k.station_code, k.seq,
               k.run_date + to_minutes(s.arr_min) AS sched_arr,
               k.run_date + to_minutes(s.arr_min + k.delay) AS actual_arr,
               k.delay,
               -- when it was observed = when the train got there, not import time
               COALESCE(k.run_date + to_minutes(s.arr_min + k.delay), k.run_date::TIMESTAMP), '{SOURCE}'
        FROM (
            SELECT lpad(CAST(train_no AS VARCHAR), 5, '0') AS train_no,
                   CAST(date AS DATE) AS run_date,
                   CAST(station_no AS INTEGER) AS seq,
                   upper(trim(CAST(station_name AS VARCHAR))) AS station_code,
                   CAST(round(delay) AS INTEGER) AS delay
            FROM read_csv_auto('{delay}', sample_size=-1) {tfilter}
        ) k
        LEFT JOIN k_sched s USING (train_no, seq)
        WHERE k.delay BETWEEN {DELAY_RANGE[0]} AND {DELAY_RANGE[1]}
          AND k.run_date IS NOT NULL
        ON CONFLICT DO NOTHING
    """, params)
    after = con.execute("SELECT count(*) FROM observations").fetchall()[0][0]
    return {"observations_added": after - before,
            "trains": con.execute(f"SELECT count(*) FROM trains WHERE source='{SOURCE}'").fetchall()[0][0]}


def main() -> None:
    import config
    from db import session

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="Kaggle zip or folder with the CSVs")
    ap.add_argument("--inspect", action="store_true", help="print headers and sample rows, import nothing")
    ap.add_argument("--trains", nargs="*")
    ap.add_argument("--db", default=None, help="default: the live database")
    args = ap.parse_args()
    workdir = config.ROOT / "data" / "raw" / "kaggle"
    if args.inspect:
        inspect(Path(args.src), workdir)
        return
    with session(args.db or config.db_path("live")) as con:
        print(import_history(con, Path(args.src), workdir, args.trains))


if __name__ == "__main__":
    main()

import zipfile
from datetime import date, datetime

import pytest

from analytics.queries import train_summary
from db import DataMixError, connect, one
from db.seed import generate
from ingest.kaggle_import import ImportFormatError, import_history

# Real layout: origin has no arrival time, only a departure; times are HH:MM:SS.
SCHED = """station_no,station_name,distance_from_origin,arrival_day,arrival_time,departure_day,departure_time,train_no
1,MMCT,0,1,,1,17:00:00,12951
2,BRC,392,1,21:06:00,1,21:16:00,12951
3,RTM,653,2,00:25:00,2,00:28:00,12951
4,NDLS,1386,2,08:32:00,2,,12951
1,AAA,0,1,,1,10:00:00,01234
2,BBB,50,1,11:00:00,1,,01234
"""
DETAILS = "train_no,train_name,type_code\n12951,Mumbai Rajdhani,RAJ\n1234,Local,PASS\n"
STATIONS = "station_name,station_full_name,station_zone\nMMCT,Mumbai Central,WR\nNDLS,New Delhi,NR\n"


def _delays():
    rows = ["date,train_no,station_no,station_name,delay"]
    # 6 runs of 12951; destination (NDLS) delays 20,15,5,40,0,50 ; one absurd value dropped
    for i, d in enumerate([20, 15, 5, 40, 0, 50]):
        day = f"2025-03-{10 + i:02d}"
        rows += [f"{day},12951,1,MMCT,0", f"{day},12951,2,BRC,{d // 2}",
                 f"{day},12951,3,RTM,{d}", f"{day},12951,4,NDLS,{d}"]
    rows.append("2025-03-20,12951,4,NDLS,99999")
    rows.append("2025-03-10,1234,2,BBB,3")
    return "\n".join(rows) + "\n"


@pytest.fixture
def kaggle_zip(tmp_path):
    z = tmp_path / "archive.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("data/combined_schedule.csv", SCHED)
        f.writestr("data/train_details.csv", DETAILS)
        f.writestr("data/station_full_names.csv", STATIONS)
        f.writestr("data/combined_delay.csv", _delays())
    return z


def test_import_and_analyse(kaggle_zip, tmp_path):
    con = connect(":memory:")
    res = import_history(con, kaggle_zip, tmp_path / "work")
    assert res == {"observations_added": 25, "trains": 2}          # 24 + 1, absurd delay dropped
    assert one(con, "SELECT name, origin, destination, source FROM trains WHERE train_no='12951'") == \
        ("Mumbai Rajdhani", "MMCT", "NDLS", "kaggle-etrain")
    assert one(con, "SELECT name FROM stations WHERE station_code='NDLS'") == ("New Delhi",)
    # leading zeros restored on short train numbers
    assert one(con, "SELECT count(*) FROM trains WHERE train_no='01234'") == (1,)
    # RTM is day 2, 00:25 -> next day; delay 20 on the first run
    assert one(con, """SELECT sched_arr, actual_arr FROM observations
                       WHERE train_no='12951' AND station_code='RTM' AND run_date='2025-03-10'""") == \
        (datetime(2025, 3, 11, 0, 25), datetime(2025, 3, 11, 0, 45))
    # origin falls back to its departure time
    assert one(con, """SELECT sched_arr FROM observations
                       WHERE train_no='12951' AND station_code='MMCT' AND run_date='2025-03-10'""") == \
        (datetime(2025, 3, 10, 17, 0),)
    # observed_at is when the train got there, not import time
    assert one(con, """SELECT observed_at FROM observations
                       WHERE train_no='12951' AND station_code='RTM' AND run_date='2025-03-10'""") == \
        (datetime(2025, 3, 11, 0, 45),)
    s = train_summary(con, "12951")
    assert (s["runs"], s["late_runs"], s["max_delay_min"]) == (6, 3, 50)


def test_import_replaces_code_only_station_names(kaggle_zip, tmp_path):
    con = connect(":memory:")
    con.execute("INSERT INTO stations VALUES ('NDLS','NDLS'),('MMCT','Bombay Central (kept)')")
    import_history(con, kaggle_zip, tmp_path / "work")
    assert one(con, "SELECT name FROM stations WHERE station_code='NDLS'") == ("New Delhi",)
    assert one(con, "SELECT name FROM stations WHERE station_code='MMCT'") == ("Bombay Central (kept)",)


def test_import_filtered_trains(kaggle_zip, tmp_path):
    con = connect(":memory:")
    res = import_history(con, kaggle_zip, tmp_path / "work", trains=["12951"])
    assert res["trains"] == 1 and res["observations_added"] == 24


def test_wrong_format_is_refused_before_writing(tmp_path):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("combined_schedule.csv", SCHED)
        f.writestr("train_details.csv", DETAILS)
        f.writestr("combined_delay.csv", "day,train,stn,mins\n2025-01-01,1,A,3\n")
    con = connect(":memory:")
    with pytest.raises(ImportFormatError, match="expected columns"):
        import_history(con, z, tmp_path / "w")
    assert one(con, "SELECT count(*) FROM trains") == (0,)


def test_refused_into_synthetic_db(kaggle_zip, tmp_path):
    con = connect(":memory:")
    generate(con, seed=1, end=date(2026, 1, 31))
    with pytest.raises(DataMixError):
        import_history(con, kaggle_zip, tmp_path / "w")

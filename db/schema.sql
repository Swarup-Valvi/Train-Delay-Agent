-- Train Delay Agent schema (DuckDB)

CREATE TABLE IF NOT EXISTS trains (
    train_no     VARCHAR PRIMARY KEY,
    name         VARCHAR NOT NULL,
    origin       VARCHAR NOT NULL,   -- station_code
    destination  VARCHAR NOT NULL,   -- station_code
    source       VARCHAR NOT NULL    -- 'synthetic' or provider name
);

CREATE TABLE IF NOT EXISTS stations (
    station_code VARCHAR PRIMARY KEY,
    name         VARCHAR NOT NULL
);

-- One row per (train, run, station). Later polls overwrite the row.
CREATE TABLE IF NOT EXISTS observations (
    train_no     VARCHAR   NOT NULL,
    run_date     DATE      NOT NULL,  -- date the run departed origin
    station_code VARCHAR   NOT NULL,
    seq          INTEGER   NOT NULL,  -- stop order on the route, 1 = origin
    sched_arr    TIMESTAMP,           -- NULL if the timetable time is unknown
    actual_arr   TIMESTAMP,           -- NULL if not yet reached
    delay_min    INTEGER,             -- actual - scheduled, minutes
    observed_at  TIMESTAMP NOT NULL,
    source       VARCHAR   NOT NULL,  -- 'synthetic' or provider name
    UNIQUE (train_no, run_date, station_code)
);

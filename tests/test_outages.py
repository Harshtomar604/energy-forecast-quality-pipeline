from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import forecast
import ingest

SCHEMA = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"


def test_empty_source_response_is_logged_not_raised(monkeypatch):
    monkeypatch.setattr(ingest, "get_json", lambda url, params: {"metadata": {"datasets": ["AGWS"]}, "data": []})
    con = duckdb.connect()
    con.execute(SCHEMA.read_text())
    run_at = datetime(2026, 12, 4, 6, 17, tzinfo=timezone.utc)
    ingest.load(con, run_at, "wind", ["settlement_date", "settlement_period", "psr_type"],
                ingest.fetch_wind, date(2026, 12, 3), date(2026, 12, 3))
    assert con.execute("SELECT COUNT(*) FROM wind").fetchone()[0] == 0
    assert con.execute("SELECT rows_received, rows_written FROM ingest_log").fetchall() == [(0, 0)]


def test_backtest_skips_a_month_with_no_actuals(monkeypatch):
    monkeypatch.setattr(forecast, "N_FOLDS", 2)
    days = pd.date_range("2026-09-01", "2026-12-03", freq="D")
    df = pd.DataFrame([(d, sp) for d in days for sp in range(1, 49)], columns=["settlement_date", "settlement_period"])
    rng = np.random.default_rng(0)
    df["start_time"] = df["settlement_date"] + pd.to_timedelta((df["settlement_period"] - 1) * 30, unit="min")
    df["month"] = df["settlement_date"].dt.month
    for src in ("fc", "act"):
        for p in forecast.WIND_POINTS:
            df[f"{src}_{p}_ws"] = rng.uniform(2, 15, len(df))
    df["wind_mw"] = 800 * df["fc_north_sea_ws"] + rng.normal(0, 300, len(df))
    df["wind_persistence"] = df["wind_mw"].shift(48)
    df.loc[df["settlement_date"] >= "2026-11-28", "wind_mw"] = np.nan   # the AGWS outage
    preds = forecast.backtest(df, "wind")
    assert set(preds["fold"]) == {"2026-11"}
    assert preds["pred"].notna().any()

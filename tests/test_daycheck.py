"""Tests for analysis/daycheck.py. Run from the repository root:  python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import daycheck  # noqa: E402


def synthetic_hourly(days=400, seed=0):
    """Hourly temperature in UTC for a site at UTC+7: diurnal cycle peaking at 14:00 local time,
    a minimum near sunrise, and day-to-day anomalies that persist for a few days."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2021-01-01", periods=24 * days, freq="h")
    local_hour = (t.hour + 7) % 24
    diurnal = 4 * np.cos(2 * np.pi * (local_hour - 14) / 24)
    daily = np.zeros(days)
    for i in range(1, days):
        daily[i] = 0.7 * daily[i - 1] + rng.normal(0, 1)
    anomaly = np.repeat(daily, 24)
    return pd.Series(27 + diurnal + anomaly + rng.normal(0, 0.2, len(t)), index=t)


def test_daily_from_hourly_counts_and_values():
    h = pd.Series(np.arange(48.0), index=pd.date_range("2025-01-01", periods=48, freq="h"))
    utc = daycheck.daily_from_hourly(h, 0)
    assert list(utc.values) == [11.5, 35.5]
    local = daycheck.daily_from_hourly(h, 7)  # first and last local days are incomplete and dropped
    assert len(local) == 1 and local.iloc[0] == pytest.approx(np.arange(17, 41).mean())


def test_daily_from_hourly_accumulated_shifts_one_hour():
    h = pd.Series(1.0, index=pd.date_range("2025-01-01 01:00", periods=48, freq="h"))
    s = daycheck.daily_from_hourly(h, 0, how="sum", accumulated=True)
    assert s.iloc[0] == 24.0


@pytest.mark.parametrize("offset", [0, 7])
def test_match_day_definition_recovers_offset(offset):
    hourly = synthetic_hourly()
    daily = daycheck.daily_from_hourly(hourly, offset, how="min").round(1)
    res = daycheck.match_day_definition(daily, hourly, offsets=(0, 7), how="min")
    assert res.utc_offset_hours.iloc[0] == offset
    assert res.mae.iloc[0] < 0.06  # rounding to 0.1 gives at most 0.05


def test_lagged_correlation_detects_shifted_minimum():
    hourly = synthetic_hourly(days=730, seed=1)
    station = daycheck.daily_from_hourly(hourly, 7, how="min")  # local days
    grid_utc = daycheck.daily_from_hourly(hourly, 0, how="min")  # UTC days
    r = daycheck.lagged_anomaly_correlation(station, grid_utc)
    assert daycheck.lean(r)["asymmetry"] > 0.1
    same = daycheck.lagged_anomaly_correlation(station, station)
    assert daycheck.lean(same)["best_lag"] == 0
    assert abs(daycheck.lean(same)["asymmetry"]) < 1e-9


def test_overlap_table():
    t = daycheck.overlap_table()
    assert list(t.utc_offset_hours) == list(range(-12, 15))
    row = t.set_index("utc_offset_hours")
    assert row.loc[7, "overlap_h"] == 7 and row.loc[7, "gap_h"] == 0
    assert row.loc[-5, "overlap_h"] == 0 and row.loc[-5, "gap_h"] == 5
    assert row.loc[0, "gap_h"] == 0 and np.signbit(row.loc[0, "gap_h"]) == False  # noqa: E712
    assert daycheck.overlap_hours(7, rain_day_start_local=-1)["overlap_h"] == 8

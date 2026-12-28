"""daycheck: find out which hours a daily value stands for.

Daily products do not always say whether their days run over local time or
over Coordinated Universal Time (UTC). A value dated one day before the rain
can then overlap the rain day. This module offers three checks, used in the
paper "Day-Boundary Leakage in Antecedent Predictors of Extreme Rainfall":

1. ``lagged_anomaly_correlation`` compares a daily series with a reference
   whose day definition is known (for example a station) at lags of -2 to +2
   days. A series with the same day definition agrees best at lag 0 and about
   equally well on both sides; a shifted series leans to one side. The daily
   minimum temperature, which occurs near sunrise, shows a shift most clearly.
2. ``match_day_definition`` aggregates hourly data over days that start at
   different UTC offsets and reports which offset reproduces the daily file.
3. ``overlap_hours`` gives the overlap (or gap) between a UTC day dated t-1
   and a local day t for any time-zone offset.

Only NumPy and pandas are needed.

Example (Table 3 of the paper)::

    python daycheck_example.py
"""

from __future__ import annotations

__version__ = "1.0.0"

import numpy as np
import pandas as pd

__all__ = [
    "__version__",
    "anomalies",
    "lagged_anomaly_correlation",
    "lean",
    "daily_from_hourly",
    "match_day_definition",
    "overlap_hours",
    "overlap_table",
]


def anomalies(x: pd.Series, window: int = 31, min_periods: int = 10) -> pd.Series:
    """Departures from a centred running mean, which removes the seasonal cycle.

    ``x`` is a daily series on a regular date index (missing days as NaN).
    """
    return x - x.rolling(window, center=True, min_periods=min_periods).mean()


def lagged_anomaly_correlation(
    reference: pd.Series,
    candidate: pd.Series,
    lags=range(-2, 3),
    window: int = 31,
) -> pd.Series:
    """Correlation of anomalies of ``reference`` on day t with ``candidate`` dated t-k.

    Both series must share a regular daily index. A positive k compares the
    reference with the candidate value dated k days earlier. If the candidate
    agrees better at k = +1 than at k = -1, its day ends later than that of
    the reference, as it does for a UTC day east of Greenwich.
    """
    idx = reference.index.union(candidate.index)
    a = anomalies(reference.reindex(idx), window)
    b = anomalies(candidate.reindex(idx), window)
    return pd.Series({k: a.corr(b.shift(k)) for k in lags}, name="r")


def lean(r: pd.Series) -> dict:
    """Summarise a result of ``lagged_anomaly_correlation``.

    Returns the lag of the highest correlation and the asymmetry r(+1) - r(-1):
    near zero for the same day definition, positive when the candidate's day
    ends later than the reference's, negative when it ends earlier.
    """
    return {"best_lag": int(r.idxmax()), "asymmetry": float(r.get(1, np.nan) - r.get(-1, np.nan))}


def daily_from_hourly(
    hourly: pd.Series,
    utc_offset_hours: float,
    how: str = "mean",
    accumulated: bool = False,
) -> pd.Series:
    """Aggregate hourly values (index in UTC, timezone-naive) over days of a given offset.

    ``utc_offset_hours`` = 0 gives UTC days, 7 gives days in Western Indonesian
    Time. With ``accumulated=True`` each value is taken to refer to the hour
    before its time stamp, as for hourly rainfall, and is moved back by one
    hour before the days are formed. ``how`` is any pandas aggregation name
    ("mean", "min", "max", "sum"). Days with fewer than 24 values are dropped.
    """
    t = hourly.index + pd.Timedelta(hours=utc_offset_hours)
    if accumulated:
        t = t - pd.Timedelta(hours=1)
    s = pd.Series(hourly.to_numpy(), index=t)
    g = s.groupby(s.index.floor("D"))
    out = g.agg(how)
    return out[g.count() == 24]


def match_day_definition(
    daily: pd.Series,
    hourly: pd.Series,
    offsets=(0, 7),
    how: str = "mean",
    accumulated: bool = False,
) -> pd.DataFrame:
    """Mean absolute difference between a daily file and hourly data aggregated at each offset.

    The offset with the smallest difference, ideally close to the rounding of
    the file, is the day definition of the file.
    """
    rows = []
    for h in offsets:
        x = daily_from_hourly(hourly, h, how, accumulated)
        j = daily.dropna().index.intersection(x.index)
        rows.append({"utc_offset_hours": h, "n_days": len(j), "mae": float((daily[j] - x[j]).abs().mean())})
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def overlap_hours(utc_offset_hours: float, rain_day_start_local: float = 0.0) -> dict:
    """Overlap or gap between the UTC day dated t-1 and the local rain day t.

    The UTC day dated t-1 ends at local time ``utc_offset_hours`` on day t.
    The rain day starts at ``rain_day_start_local`` hours after local midnight
    (0 for midnight, -1 for 23:00 the evening before). East of Greenwich the
    UTC day overlaps the rain day; west of it, it ends before the rain day
    starts and leaves a gap.
    """
    d = float(utc_offset_hours - rain_day_start_local)
    return {"utc_offset_hours": utc_offset_hours, "overlap_h": max(d, 0.0), "gap_h": max(-d, 0.0) + 0.0,
            "overlap_share_of_window": max(d, 0.0) / 24.0}


def overlap_table(offsets=None, rain_day_start_local: float = 0.0) -> pd.DataFrame:
    """``overlap_hours`` for a range of offsets (default UTC-12 to UTC+14)."""
    if offsets is None:
        offsets = range(-12, 15)
    return pd.DataFrame([overlap_hours(h, rain_day_start_local) for h in offsets])

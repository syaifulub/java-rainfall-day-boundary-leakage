"""Reproduce Table 3 of the paper with daycheck.lagged_anomaly_correlation.

Run from the folder ``analysis``:  python daycheck_example.py

Pressure and wind speed come from openmeteo_cache.zip and cover all 13
stations, as in the paper. Temperature and humidity come from the daily file
with UTC days; this repository holds it only for the cells of the merged table
(paper_outputs/java_era5_daily_2021_2025_analysis.csv.gz), which include 6 of
the 13 station regencies, so those rows use 6 stations. With the full daily
file (Curah_Hujan_Indonesia_Harian.csv, not included) compare_sources.py gives
the published values for all 13.
"""

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so that daycheck is found when the script is run from another folder
from daycheck import lagged_anomaly_correlation, lean, overlap_table  # noqa: E402

with zipfile.ZipFile(HERE / "openmeteo_cache.zip") as z:
    era5 = pd.concat(
        [pd.read_csv(io.BytesIO(z.read(n)), parse_dates=["time"]) for n in sorted(z.namelist()) if n.endswith(".csv")]
    ).rename(columns={"time": "date"})
utc_file = pd.read_csv(
    HERE / "paper_outputs/java_era5_daily_2021_2025_analysis.csv.gz",
    usecols=["provinsi", "kabupaten_kota", "date", "tavg", "tmax", "tmin", "rhum"],
    parse_dates=["date"],
)
stations = pd.read_csv(HERE / "data/meteostat_java_daily_1981_2025_filled.csv.gz", dtype={"station_id": str}, parse_dates=["date"])
match = pd.read_csv(HERE / "data/station_regency_match.csv", dtype={"station_id": str})
match = match[match.used]

days = pd.date_range("2021-01-02", "2025-12-31")
columns = {
    "pres": ("pressure_msl_mean", era5),
    "wspd": ("wind_speed_10m_mean", era5),
    "rhum": ("rhum", utc_file),
    "tavg": ("tavg", utc_file),
    "tmax": ("tmax", utc_file),
    "tmin": ("tmin", utc_file),
}
rows = []
for _, m in match.iterrows():
    ref = stations[stations.station_id == m.station_id].set_index("date").reindex(days)
    for var, (col, src) in columns.items():
        g = src[(src.provinsi == m.provinsi) & (src.kabupaten_kota == m.kabupaten_kota)]
        if g.empty:
            continue
        cand = g.set_index("date")[col].reindex(days)
        r = lagged_anomaly_correlation(ref[var], cand)
        rows += [{"variable": var, "station": m.station_id, "k": k, "r": v} for k, v in r.items()]

res = pd.DataFrame(rows)
table = res.groupby(["variable", "k"]).r.mean().unstack()
n = res.groupby("variable").station.nunique()
table.insert(0, "stations", n)
order = ["pres", "wspd", "rhum", "tavg", "tmax", "tmin"]
print("Mean correlation of 31-day anomalies, station day t against gridded value dated t-k")
print(table.loc[order].round(2).to_string())
print()
for v in order:
    print(v, lean(table.loc[v, [-2, -1, 0, 1, 2]]))
published = pd.read_csv(HERE / "paper_outputs/tables/day_alignment.csv", index_col=0)
published.columns = published.columns.astype(int)
print()
print("Difference from the published Table 3 (13 stations):")
print((table.loc[order, [-2, -1, 0, 1, 2]] - published.loc[order]).round(3).to_string())
print()
print("Overlap of the UTC day dated t-1 with a local rain day starting at midnight:")
print(overlap_table([-8, -5, 0, 1, 3, 5.5, 7, 8, 9, 10, 12]).to_string(index=False))

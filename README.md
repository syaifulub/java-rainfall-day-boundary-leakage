# Day-boundary leakage in data-driven environmental models

Code, data, and the `daycheck` Python module for the manuscript

> Anam S, Zarkasi A, Jamaluddin AH, Dani ATR, Bukhori HA. *Day-Boundary Leakage in Data-Driven Environmental Models: Detection and a Rainfall Case Study.* Submitted to *Environmental Modelling & Software*.

Daily predictors dated "one day before" the target are not always antecedent. Many daily climate products use days in Coordinated Universal Time (UTC), so east of Greenwich a previous-day value can contain the first hours of the target day. This repository

- provides `daycheck`, a small tested module that detects such mismatches and computes the overlap for any time zone;
- measures how much a seven-hour overlap inflates the skill and changes the SHAP explanations of a two-stage quantile model of extreme rainfall in Java (86 ERA5 cells, 2021-2025);
- fits a simple geometric model of the leakage share, checks how general it is, and audits how 25 published studies define the day of their daily inputs.

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

`daycheck` itself needs only NumPy and pandas. The analyses use SciPy, scikit-learn, LightGBM 4.6.0, and Matplotlib; the Colab notebooks also use XGBoost, CatBoost, and joblib.

## Using `daycheck`

```python
import pandas as pd
from daycheck import lagged_anomaly_correlation, lean, overlap_hours

# reference: a station series on local days; candidate: a gridded daily series (both indexed by date)
r = lagged_anomaly_correlation(reference, candidate)   # correlation at lags k = -2 ... +2
print(lean(r))            # {'best_lag': ..., 'asymmetry': ...}; asymmetry > 0: the candidate's days end later
print(overlap_hours(7))   # overlap_h = 7: a UTC day dated t-1 overlaps local day t at UTC+7
```

| Function | What it does |
|---|---|
| `lagged_anomaly_correlation(reference, candidate)` | correlation of 31-day anomalies of the reference on day t with the candidate dated t-k, k = -2 to +2; same day definition: best at k = 0 and symmetric |
| `lean(r)` | lag of the highest correlation and asymmetry r(+1) - r(-1); a UTC day east of Greenwich leans to k = +1, most clearly for daily minimum temperature |
| `daily_from_hourly`, `match_day_definition(daily, hourly, offsets=(0, 7))` | aggregates hourly data over days at each UTC offset and reports which offset reproduces a daily file |
| `overlap_hours(offset)`, `overlap_table()` | overlap (or gap) between a UTC day dated t-1 and local day t for any time zone (Table S17) |

`python -m pytest tests` runs the unit tests, which use synthetic hourly data and need no download.

## Reproducing the paper

All commands run from `analysis/` unless noted, need no download, and write to `analysis/paper_outputs/`.

| Command | Paper item | Time |
|---|---|---|
| `python daycheck_example.py` | Table 3 (day definition of the predictor files) | seconds |
| `python daycheck_verification.py` | Table S19, data of Fig. 4 (synthetic shifts) | about 1 min |
| `python plot_daycheck_verification.py` | Fig. 4 | seconds |
| `python hourly_check.py` | Table 4 (leakage from hourly windows) | seconds |
| `python figleak.py` | Fig. 3 | seconds |
| `python make_figures.py` | Figs 2, 5, 6 and S1-S8 | seconds |
| `python leakage_geometry.py` | Eq. 2, Table S20, Fig. S9 (geometric model, permutation null) | seconds |
| `python generalisation.py` | Table S22 (seasons, regions, 17-h overlap, other targets); `--no-fit` skips the refits | about 5 min |
| `python hyperparameter_sensitivity.py` | Table S18 | about 6 min |
| `python leak1.py` | Table S4 (scores by date of the daily file) | several minutes |

Fig. 1 is a schematic (`paper_outputs/figs/Fig1_workflow_schematic.pdf`).

Further analyses:

- **SHAP leakage bootstrap (Table S11).** `cd analysis/leak_shap && python leak_shap_bootstrap.py ../paper_outputs/java_era5_daily_2021_2025_analysis.csv.gz ../wib_results/results.json ../wib_results/bootstrap_draws_LAG.npz`. Needs a C compiler and about 25 minutes on two cores. Summaries with bootstrap medians and groups of predictors are in `paper_outputs/tables/shap_bootstrap_summary.csv` (Tables 8 and S11).
- **Latitude and region refits (Table S14).** From `analysis/latitude_region/`: `latitude_region.py DATA ../leak_shap/leak_shap_bootstrap.py`, then `bootstrap.py` and `summarise.py` with the same arguments.
- **Comparison with stations (Tables 3 and S1).** `compare_sources.py` needs `unzip openmeteo_cache.zip` and the daily temperature and humidity file `Curah_Hujan_Indonesia_Harian.csv` (40 MB, not included) in `analysis/`; the merged daily table holds the columns used elsewhere.
- **Full analysis (Google Colab, comments in Indonesian).**
  1. `Kebocoran_Batas_Hari_Per_Jam.ipynb`: identifies the day definition, downloads hourly ERA5-Land data for 86 cells, and measures the leakage. Output: `hourly_results/`.
  2. `Analisis_Jendela_WIB_dan_Ketahanan.ipynb`: benchmark, SHAP, bootstrap (B = 300, seed 42), other learners, test year 2024, station rainfall. Output: `wib_results/`.
  3. `Bootstrap_Kebocoran_dan_Stasiun.ipynb`: drivers at 13 station sites with station and ERA5 rainfall. Output: `station_wib/`.
- **Literature audit (Table S21).** `literature_audit/day_definition_audit.csv` (coded table) and `day_definition_audit_task.md` (protocol).

## Predictor windows

Primary analysis (LAG): all meteorological predictors from local day t-1. `LAG_17H`: temperature and humidity from the UTC day dated t-2 (ends 17 h before the rain day). `LAG_OV`: temperature and humidity from the UTC day dated t-1, which overlaps the rain day by 7 h. The ERA5 rain day runs from 23:00 to 23:00 local time (verified with hourly rainfall).

## Repository layout

```
analysis/
  daycheck.py                      module
  *.py                             analysis and figure scripts (table above)
  *.ipynb                          Colab notebooks of the full analysis
  data/                            Meteostat station records and station metadata
  paper_outputs/                   merged daily data, results.json, tables/, figs/
  hourly_results/, wib_results/,   outputs of the notebooks used by the scripts
  station_wib/, leak_shap/,
  latitude_region/
  literature_audit/                audit of 25 published studies
  openmeteo_cache.zip              ERA5 daily rainfall, wind, pressure for 119 locations, local days
tests/test_daycheck.py             unit tests
```

## Data sources and licences

| Data | Source | Licence |
|---|---|---|
| ERA5 rainfall, wind, pressure; ERA5-Land temperature and humidity | [Weather data by Open-Meteo.com](https://open-meteo.com/), based on ERA5 (doi:10.24381/cds.adbb2d47) and ERA5-Land (doi:10.24381/cds.e2161bac) | CC BY 4.0 |
| Daily records of 13 stations | [Meteostat](https://meteostat.net) and its data providers | CC BY 4.0 |
| Coastline | [Natural Earth](https://www.naturalearthdata.com) | public domain |

The data were subset, merged, and aggregated to daily values. ERA5 and ERA5-Land contain modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it. The code is released under the MIT licence (`LICENSE`), which does not cover the data.

## Citation

If you use `daycheck` or these data, please cite the archived release (`CITATION.cff`; DOI added on release) and the paper.

## Contact

Syaiful Anam, Department of Mathematics, Universitas Brawijaya (syaiful@ub.ac.id)

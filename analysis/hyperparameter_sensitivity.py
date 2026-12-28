"""Sensitivity of skill and SHAP shares to the LightGBM hyperparameters (Table S18).

Run from the folder ``analysis``:  python hyperparameter_sensitivity.py
Needs LightGBM 4.6.0; about 6 minutes on two cores. Writes
paper_outputs/tables/hyperparameter_skill.csv and hyperparameter_shap.csv.

The predictors of LAG_17H (suffix __s) and LAG_OV (suffix __o) come from the
daily file with UTC days. Training 2021-2023, calibration 2024, test 2025, as
in the main analysis. SHAP: path-dependent TreeSHAP from LightGBM
(pred_contrib) on the same 3,000 test wet days as the main analysis.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "paper_outputs" / "tables"

d = pd.read_csv(HERE / "paper_outputs/java_era5_daily_2021_2025_analysis.csv.gz", parse_dates=["date"])
m, h = d.date.dt.month, d.date.dt.dayofyear
d["m_sin"], d["m_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
d["d_sin"], d["d_cos"] = np.sin(2 * np.pi * h / 365.25), np.cos(2 * np.pi * h / 365.25)
w = d[d.wet == 1].copy()
TR, VA, TE = w[w.year.isin([2021, 2022, 2023])], w[w.year == 2024], w[w.year == 2025]
MET = ["tavg", "tmin", "tmax", "rhum", "wspd", "pres"]
STATIC = ["latitude", "longitude", "elevation_m"]
CAL = ["m_sin", "m_cos", "d_sin", "d_cos"]
TAUS = [0.5, 0.75, 0.9, 0.95, 0.99]
SEED = 42
BASE = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
CFG = {
    "base (paper)": BASE,
    "shallow: 15 leaves, min 50": {**BASE, "num_leaves": 15, "min_child_samples": 50},
    "deep: 63 leaves, min 10, 800 trees": {**BASE, "num_leaves": 63, "min_child_samples": 10, "n_estimators": 800},
    "slow: lr 0.01, 1500 trees, L2 1": {**BASE, "learning_rate": 0.01, "n_estimators": 1500, "reg_lambda": 1.0},
}
GROUPS = {"Relative humidity": [3], "Wind speed": [4], "Pressure": [5], "Temperature (3)": [0, 1, 2],
          "Calendar (4)": [9, 10, 11, 12], "Location (3)": [6, 7, 8], "Latitude": [6]}


def mk(t, cfg):
    return LGBMRegressor(objective="quantile", alpha=t, random_state=SEED, verbose=-1, **cfg)


def pin(y, q, t):
    u = y - q
    return np.mean(np.maximum(t * u, (t - 1) * u))


def stage_b(suffix, cfg):
    """Calibrated (validation residual quantile) and rearranged quantiles; pinball loss and coverage error per quantile."""
    F = [c + suffix for c in MET] + STATIC + CAL
    cal = {}
    for t in TAUS:
        mdl = mk(t, cfg).fit(TR[F].values, TR.prcp.values)
        cal[t] = mdl.predict(TE[F].values) + np.quantile(VA.prcp.values - mdl.predict(VA[F].values), t)
    Q = np.sort(np.column_stack([cal[t] for t in TAUS]), axis=1)
    y = TE.prcp.values
    pl = np.array([pin(y, Q[:, i], t) for i, t in enumerate(TAUS)])
    cov = np.array([abs(np.mean(y <= Q[:, i]) - t) for i, t in enumerate(TAUS)])
    return pl, cov


def shares(suffix, cfg, sub):
    F = [c + suffix for c in MET] + STATIC + CAL
    o = {}
    for t in (0.5, 0.99):
        mdl = mk(t, cfg).fit(TR[F].values, TR.prcp.values)
        a = np.abs(np.asarray(mdl.predict(sub[F].values, pred_contrib=True))[:, :-1]).sum(0)
        a = a / a.sum()
        o[t] = {g: 100 * a[ix].sum() for g, ix in GROUPS.items()}
    return o


y = TE.prcp.values
clim = TR.groupby(["station_id", "month"]).prcp.quantile(TAUS).unstack()
Qc = np.sort(clim.loc[list(zip(TE.station_id, TE.month))].values, axis=1)
plc = np.array([pin(y, Qc[:, i], t) for i, t in enumerate(TAUS)])
sub = TE.sample(3000, random_state=SEED).sort_index()

rows, shr = [], []
for name, cfg in CFG.items():
    pl17, cv17 = stage_b("__s", cfg)
    plov, _ = stage_b("__o", cfg)
    s17, sov = shares("__s", cfg, sub), shares("__o", cfg, sub)
    rows.append(dict(config=name, PL_17H=pl17.mean(), cov_17H=cv17.mean(), QSS_17H=np.mean(1 - pl17 / plc),
                     QSS099_17H=1 - pl17[-1] / plc[-1], PL_OV=plov.mean(), apparent_gain=pl17.mean() - plov.mean()))
    for g in GROUPS:
        shr.append(dict(config=name, group=g, s50_17H=s17[0.5][g], s99_17H=s17[0.99][g], delta_17H=s17[0.99][g] - s17[0.5][g],
                        OV_minus_17H_Q50=sov[0.5][g] - s17[0.5][g], OV_minus_17H_Q99=sov[0.99][g] - s17[0.99][g]))
    print(name, flush=True)

S, H = pd.DataFrame(rows), pd.DataFrame(shr)
S.to_csv(OUT / "hyperparameter_skill.csv", index=False)
H.to_csv(OUT / "hyperparameter_shap.csv", index=False)
print(S.round(4).to_string())
print(H.round(2).to_string())

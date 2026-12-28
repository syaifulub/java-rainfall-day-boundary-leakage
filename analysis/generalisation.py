"""Checks of generality without new data (Section 4.1, Table S22).

A. Second overlap: the daily ladder (leak1.json) gives windows ending -41, -17, +7 and +31 h from local
   midnight of the rain day. The window ending +31 h overlaps the rain day by 17 h (and covers 7 h after it).
   The geometric model with kappa from the hourly curve predicts G(7->31)/G(-17->7) between
   17k/(17+7k) (hours after the day carry nothing) and 24k/(17+7k) (they carry as much as the day).
B. Seasons: leakage share and kappa from the hourly curve for the wet (Nov-Apr) and dry (May-Oct) months.
C. Regions: the daily ladder refitted for west, central, and east Java (longitude terciles of the 86 cells).
D. Second targets: local-day sea-level pressure and wind speed of day t predicted with temperature and
   humidity from UTC days dated t-3, t-2, t-1, so that the step across the day boundary can be compared
   with the step before it.

Usage: python generalisation.py   (from the analysis folder; parts C and D refit LightGBM, about 20 min)
"""
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
exec(open("leak.py").read())          # fit_eval, feats_cal, model settings C
from lightgbm import LGBMRegressor

OUT = os.path.join(HERE, "paper_outputs", "tables")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)
IX = RNG.integers(0, 12, (10000, 12))
SCORES = (("PL", 1), ("F1", -1), ("Brier", 1))
ENDS = {"4": -65, "3": -41, "2": -17, "1": 7, "0": 31}


def part_a():
    L1 = json.load(open("leak1.json"))
    M = {ENDS[k]: pd.DataFrame(L1[k]["month"]) for k in ENDS}
    R = json.load(open("hourly_results/skor_era5_land.json"))
    E, sd = [-21, -17, -14, -7, 0, 7], [42, 1, 2, 3, 4]
    H = {e: np.mean([R[f"{e}|{s}"]["bulan"] for s in sd], 0) for e in E}
    rows = []
    for j, (sc, sign) in enumerate(SCORES):
        g = lambda a, b, ix=None: sign * ((M[a][sc].values if ix is None else M[a][sc].values[ix].mean(-1))
                                          - (M[b][sc].values if ix is None else M[b][sc].values[ix].mean(-1)))
        obs = g(7, 31).mean() / g(-17, 7).mean()
        obs_b = g(7, 31, IX) / g(-17, 7, IX)
        S = {e: H[e][:, j].mean() for e in E}
        Sb = {e: H[e][IX, j].mean(-1) for e in E}
        gh = lambda S, a, b: sign * (S[a] - S[b])
        k = (gh(S, 0, 7) / 7) / (gh(S, -17, 0) / 17)
        kb = (gh(Sb, 0, 7) / 7) / (gh(Sb, -17, 0) / 17)
        lo, hi = 17 * k / (17 + 7 * k), 24 * k / (17 + 7 * k)
        hib = 24 * kb / (17 + 7 * kb)
        rows.append(dict(score=sc, G_m41_m17=g(-41, -17).mean(), G_m17_7=g(-17, 7).mean(), G_7_31=g(7, 31).mean(),
                         ratio_obs=obs, ratio_lo=np.percentile(obs_b, 2.5), ratio_hi=np.percentile(obs_b, 97.5),
                         kappa=k, pred_lo=lo, pred_hi=hi, pred_hi_upper=np.percentile(hib, 97.5)))
    return pd.DataFrame(rows)


def part_b():
    R = json.load(open("hourly_results/skor_era5_land.json"))
    E, sd = [-21, -17, -14, -7, 0, 7], [42, 1, 2, 3, 4]
    H = {e: np.mean([R[f"{e}|{s}"]["bulan"] for s in sd], 0) for e in E}
    seasons = {"wet (Nov-Apr)": [11, 12, 1, 2, 3, 4], "dry (May-Oct)": [5, 6, 7, 8, 9, 10]}
    rows = []
    for nm, ms in seasons.items():
        idx = np.array(ms) - 1
        bi = idx[RNG.integers(0, len(idx), (10000, len(idx)))]
        for j, (sc, sign) in enumerate(SCORES):
            def est(ix):
                S = {e: H[e][ix, j].mean(-1) for e in E}
                g = lambda a, b: sign * (S[a] - S[b])
                return g(0, 7) / g(-17, 7), (g(0, 7) / 7) / (g(-17, 0) / 17), g(-17, 7)
            Lp, kp, Gp = est(idx[None, :])
            Lb, kb, _ = est(bi)
            rows.append(dict(season=nm, score=sc, gain=float(Gp[0]), L=float(Lp[0]), L_lo=np.percentile(Lb, 2.5),
                             L_hi=np.percentile(Lb, 97.5), kappa=float(kp[0]), k_lo=np.percentile(kb, 2.5),
                             k_hi=np.percentile(kb, 97.5)))
    return pd.DataFrame(rows)


def ladder_table():
    d = pd.read_csv("paper_outputs/java_era5_daily_2021_2025_analysis.csv.gz", parse_dates=["date"]).sort_values(
        ["station_id", "date"])
    g = d.groupby("station_id")
    for k in (1, 2, 3):
        for c in ("tavg", "tmin", "tmax", "rhum"):
            d[f"{c}_{k}"] = g[c].shift(k)
    d["wspd_1"], d["pres_1"] = g.wspd.shift(1), g.pres.shift(1)
    d = feats_cal(d)
    return d[d.date >= "2021-01-09"].copy()


BASE = ["wspd_1", "pres_1", "latitude", "longitude", "elevation_m", "m_sin", "m_cos", "d_sin", "d_cos"]
TRH = lambda k: [f"{c}_{k}" for c in ("tavg", "tmin", "tmax", "rhum")]


def part_c(d, seeds=(42, 1, 2)):
    cells = d.groupby("station_id").longitude.first()
    cut = np.quantile(cells, [1 / 3, 2 / 3])
    reg = pd.cut(cells, [-np.inf, *cut, np.inf], labels=["west", "central", "east"])
    rows = []
    for r in ["west", "central", "east"]:
        sub = d[d.station_id.isin(reg.index[reg == r])]
        res = {}
        for k in (3, 2, 1):
            m, p, s = fit_eval(sub, TRH(k) + BASE, seeds=list(seeds))
            res[ENDS[str(k)]] = m
            print(r, k, np.round(p[:3], 4), flush=True)
        for sc, sign in SCORES:
            g = lambda a, b, ix=None: sign * ((res[a][sc].values if ix is None else res[a][sc].values[ix].mean(-1))
                                              - (res[b][sc].values if ix is None else res[b][sc].values[ix].mean(-1)))
            step = g(-17, 7, IX) / np.where(g(-41, -17, IX) == 0, np.nan, g(-41, -17, IX))
            rows.append(dict(region=r, cells=int((reg == r).sum()), lon_min=float(cells[reg == r].min()),
                             lon_max=float(cells[reg == r].max()), score=sc, G_m41_m17=g(-41, -17).mean(),
                             G_m17_7=g(-17, 7).mean(), G_lo=np.percentile(g(-17, 7, IX), 2.5),
                             G_hi=np.percentile(g(-17, 7, IX), 97.5), months_positive=int((g(-17, 7) > 0).sum())))
    return pd.DataFrame(rows)


def part_d(d, seeds=(42, 1, 2)):
    tr, te = d[d.year.isin([2021, 2022, 2023, 2024])], d[d.year == 2025]
    rows = []
    for target in ("pres", "wspd"):
        rm = {}
        for k in (3, 2, 1):
            F = TRH(k) + BASE
            mon = []
            for s in seeds:
                m = LGBMRegressor(random_state=s, verbose=-1, **C["B"]["LightGBM"]).fit(tr[F].values, tr[target])
                e = (te[target].values - m.predict(te[F].values)) ** 2
                mon.append(pd.Series(e).groupby(te.ym.values).mean().values)
            rm[ENDS[str(k)]] = np.sqrt(np.mean(mon, 0))
            print(target, k, rm[ENDS[str(k)]].mean().round(4), flush=True)
        g = lambda a, b, ix=None: (rm[a] if ix is None else rm[a][ix].mean(-1)) - (rm[b] if ix is None else rm[b][ix].mean(-1))
        st = g(-17, 7, IX) / g(-41, -17, IX)
        rows.append(dict(target=target, rmse_m41=rm[-41].mean(), rmse_m17=rm[-17].mean(), rmse_7=rm[7].mean(),
                         G_m41_m17=g(-41, -17).mean(), G_m17_7=g(-17, 7).mean(),
                         G_lo=np.percentile(g(-17, 7, IX), 2.5), G_hi=np.percentile(g(-17, 7, IX), 97.5),
                         step_ratio=g(-17, 7).mean() / g(-41, -17).mean(),
                         step_lo=np.nanpercentile(st, 2.5), step_hi=np.nanpercentile(st, 97.5),
                         months_positive=int((g(-17, 7) > 0).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    a, b = part_a(), part_b()
    a.to_csv(os.path.join(OUT, "generalisation_second_overlap.csv"), index=False)
    b.to_csv(os.path.join(OUT, "generalisation_seasons.csv"), index=False)
    print(a.round(3).to_string()); print(b.round(3).to_string())
    if "--no-fit" not in sys.argv:
        d = ladder_table()
        dd = part_d(d); dd.to_csv(os.path.join(OUT, "generalisation_second_targets.csv"), index=False); print(dd.round(4).to_string())
        c = part_c(d); c.to_csv(os.path.join(OUT, "generalisation_regions.csv"), index=False); print(c.round(4).to_string())

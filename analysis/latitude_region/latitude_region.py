# Does the latitude gain (Q0.50 -> Q0.99) come from southern Central Java?  Refits without that region, with paired month resamples,
# and refits without every other box of the same size. Usage: python latitude_region.py DATA LEAK_SHAP_SCRIPT
import sys, re, json, time, numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
import warnings; warnings.filterwarnings("ignore")
from lightgbm import LGBMRegressor
src = open(sys.argv[2]).read()
SEED, B, SHAP_N = 42, 300, 3000
exec(src[src.index("def make_lgbm"):src.index("d = pd.read_csv")])          # model and TreeSHAP of the leakage bootstrap
d = pd.read_csv(sys.argv[1], parse_dates=["date"]); m, h = d.date.dt.month, d.date.dt.dayofyear
d["m_sin"], d["m_cos"], d["d_sin"], d["d_cos"] = np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12), np.sin(2*np.pi*h/365.25), np.cos(2*np.pi*h/365.25)
w = d[d.wet == 1]; tr = w[w.year.isin([2021, 2022, 2023])]; sub = w[w.year == 2025].sample(SHAP_N, random_state=SEED).sort_index()
gt = {k: np.flatnonzero(tr.ym.values == k) for k in np.unique(tr.ym)}; gs = {k: np.flatnonzero(sub.ym.values == k) for k in np.unique(sub.ym)}
kt, ks = np.array(list(gt)), np.array(list(gs)); rg = np.random.default_rng(SEED); dr = [(rg.choice(kt, len(kt)), rg.choice(ks, len(ks))) for _ in range(B)]
MET = ["tavg", "tmin", "tmax", "rhum", "wspd", "pres"]; ST = ["latitude", "longitude", "elevation_m"]; CAL = ["m_sin", "m_cos", "d_sin", "d_cos"]
c = d.drop_duplicates("station_id")[["station_id", "provinsi", "kabupaten_kota", "grid_lat", "grid_lon"]]
def box(la0, la1, lo0, lo1): return list(c.station_id[c.grid_lat.between(la0, la1) & c.grid_lon.between(lo0, lo1)])
REG = box(-7.75, -7.5, 109.0, 109.75)          # south coast and foothills of Central Java around the four high-P99 cells
WIDE = box(-7.75, -7.0, 108.5, 110.25)          # whole area of ERA5 cells with P99 above about 60 mm
def share(F, out, b=None, n_jobs=1):
    a, s = ~tr.station_id.isin(out).values, ~sub.station_id.isin(out).values; X, y, Xs = tr[F].values.astype(float), tr.prcp.values, sub[F].values.astype(float)
    if b is None: i, u, k = np.flatnonzero(a), np.flatnonzero(s), np.ones(s.sum())
    else:
        i = np.concatenate([gt[q] for q in dr[b][0]]); i = i[a[i]]
        u, k = np.unique(np.concatenate([gs[q] for q in dr[b][1]]), return_counts=True); k = k[s[u]]; u = u[s[u]]
    o = []
    for t in (.5, .99):
        v = (np.abs(tree_shap_fast(make_lgbm(t).set_params(n_jobs=n_jobs).fit(X[i], y[i]), Xs[u])) * k[:, None]).sum(0); o.append(v / v.sum())
    return np.array(o)
if __name__ == "__main__":
    print("REG", c[c.station_id.isin(REG)].to_string()); print("WIDE", len(WIDE))
    P99 = w.groupby("station_id").prcp.quantile(.99); out = {}; t0 = time.time()
    for nm, akh in (("LAG_17H", "__s"), ("LAG_OV", "__o")):
        F = [x + akh for x in MET] + ST + CAL
        for r, l in (("all", []), ("without REG", REG), ("without WIDE", WIDE)):
            p = share(F, l, n_jobs=2); out[nm, r] = p; print(nm, r, len(l), "lat %.1f -> %.1f  shift %+.1f" % (100*p[0, 6], 100*p[1, 6], 100*(p[1, 6]-p[0, 6])), "loc shift %+.1f" % (100*(p[1, 6:9].sum()-p[0, 6:9].sum())), "%.0fs" % (time.time()-t0), flush=True)
    F = [x + "__s" for x in MET] + ST + CAL; seen = set(); rows = []
    for la in np.arange(-8.5, -5.9, .25):
        for lo in np.arange(105.5, 114.5, .25):
            l = box(la, la+.25, lo, lo+.75)
            if len(l) >= len(REG)-1 and tuple(l) not in seen:
                seen.add(tuple(l)); p = share(F, l, n_jobs=2); rows.append(dict(lat0=la, lon0=lo, n=len(l), P99=P99[l].mean(), shift=100*(p[1, 6]-p[0, 6]), reg=len(set(l) & set(REG))))
    T = pd.DataFrame(rows).sort_values("shift"); T.to_csv("boxes.csv", index=False); print(len(T)); print(T.round(2).to_string())

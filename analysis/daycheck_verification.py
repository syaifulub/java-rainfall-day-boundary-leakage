"""Verification of the day-definition check with synthetic shifts (Fig. 4 and Table S19 of the paper).

Run from the folder ``analysis``:  python daycheck_verification.py
Takes well under a minute. Writes paper_outputs/tables/daycheck_verification.csv
(mean over 13 stations) and daycheck_verification_stations.csv (each station).

ERA5 sea-level pressure and wind speed over local days (openmeteo_cache.zip)
are paired with the 13 Meteostat stations. A day that ends h hours later
(h > 0) or earlier (h < 0) is emulated by mixing neighbouring daily means with
weight |h|/24, and the asymmetry r(+1) - r(-1) of
daycheck.lagged_anomaly_correlation is computed for h = -12 ... +12.
Mean: 95% interval from 2,000 resamples of stations. Single station: a shift
is detected when the 95% interval from 300 resamples of months excludes zero
with the correct sign; at h = 0 that share is the false-alarm rate.
"""

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import daycheck  # noqa: E402

OUT = HERE / "paper_outputs" / "tables"
with zipfile.ZipFile(HERE / "openmeteo_cache.zip") as z:
    era5 = pd.concat(
        [pd.read_csv(io.BytesIO(z.read(n)), parse_dates=["time"]) for n in sorted(z.namelist()) if n.endswith(".csv")]
    ).rename(columns={"time": "date"})
st = pd.read_csv(HERE / "data/meteostat_java_daily_1981_2025_filled.csv.gz", dtype={"station_id": str}, parse_dates=["date"])
mt = pd.read_csv(HERE / "data/station_regency_match.csv", dtype={"station_id": str})
mt = mt[mt.used]
days = pd.date_range("2021-01-02", "2025-12-31")
pairs = {}
for _, m in mt.iterrows():
    ref = st[st.station_id == m.station_id].set_index("date").reindex(days)
    g = era5[(era5.provinsi == m.provinsi) & (era5.kabupaten_kota == m.kabupaten_kota)].set_index("date").reindex(days)
    pairs[m.station_id] = {"pres": (ref.pres, g.pressure_msl_mean), "wspd": (ref.wspd, g.wind_speed_10m_mean)}


def shifted(g, h):
    a = abs(h) / 24
    return (1 - a) * g + a * (g.shift(-1) if h > 0 else g.shift(1))


def corr(x, y):
    x = x - x.mean()
    y = y - y.mean()
    return (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())


H = list(range(-12, 13))
rows = []
for var in ["pres", "wspd"]:
    for sid, P in pairs.items():
        ref, g = P[var]
        for h in H:
            r = daycheck.lagged_anomaly_correlation(ref, shifted(g, h))
            rows.append(dict(variable=var, station=sid, offset_h=h, asym=r[1] - r[-1]))
V = pd.DataFrame(rows)

rng = np.random.default_rng(42)
summ = []
for (var, h), grp in V.groupby(["variable", "offset_h"]):
    x = grp.asym.values
    bs = np.array([rng.choice(x, len(x)).mean() for _ in range(2000)])
    summ.append(dict(variable=var, offset_h=h, mean_asym=x.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                     stations_sign_correct=int((np.sign(x) == np.sign(h)).sum()) if h != 0 else np.nan, n=len(x)))
pd.DataFrame(summ).to_csv(OUT / "daycheck_verification.csv", index=False)

rng = np.random.default_rng(42)
rows = []
for var in ["pres", "wspd"]:
    for sid, P in pairs.items():
        ref, g = P[var]
        a = daycheck.anomalies(ref)
        for h in H:
            b = daycheck.anomalies(shifted(g, h))
            df = pd.DataFrame({"a": a, "bp": b.shift(1), "bm": b.shift(-1)}).dropna()
            mon = df.index.to_period("M")
            ui = np.unique(mon)
            idx = {u: np.flatnonzero(mon == u) for u in ui}
            A_, P_, M_ = df.a.values, df.bp.values, df.bm.values
            obs = corr(A_, P_) - corr(A_, M_)
            bs = np.empty(300)
            for i in range(300):
                ii = np.concatenate([idx[u] for u in rng.choice(ui, len(ui))])
                bs[i] = corr(A_[ii], P_[ii]) - corr(A_[ii], M_[ii])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(variable=var, station=sid, offset_h=h, asym=obs, lo=lo, hi=hi,
                             detected=(lo > 0 and h > 0) or (hi < 0 and h < 0), false_alarm=(h == 0 and (lo > 0 or hi < 0))))
D = pd.DataFrame(rows)
D.to_csv(OUT / "daycheck_verification_stations.csv", index=False)
rate = D.groupby(["variable", "offset_h"]).agg(detect_rate=("detected", "mean"), false_alarm=("false_alarm", "mean"))
print(rate.unstack(0).round(2).to_string())

# ---- Calibration of the single-station test (Table S19)
# Moving-block bootstraps of 1, 3, and 12 months, and an empirical threshold: the 95th percentile of
# |asymmetry| of the other 12 unshifted pairs (leave one station out).
rng = np.random.default_rng(42)
BL = [1, 3, 12]
rows = []
for var in ["pres", "wspd"]:
    for sid, P in pairs.items():
        ref, g = P[var]
        a = daycheck.anomalies(ref)
        for h in H:
            b = daycheck.anomalies(shifted(g, h))
            df = pd.DataFrame({"a": a, "bp": b.shift(1), "bm": b.shift(-1)}).dropna()
            mon = df.index.to_period("M")
            ui = np.unique(mon)
            nm = len(ui)
            idx = [np.flatnonzero(mon == u) for u in ui]
            A_, P_, M_ = df.a.values, df.bp.values, df.bm.values
            rec = dict(variable=var, station=sid, offset_h=h, asym=corr(A_, P_) - corr(A_, M_))
            for L in BL:
                starts = np.arange(nm - L + 1)
                k = int(np.ceil(nm / L))
                bs = np.empty(300)
                for i in range(300):
                    mm = np.concatenate([np.arange(s0, s0 + L) for s0 in rng.choice(starts, k)])[:nm]
                    ii = np.concatenate([idx[j] for j in mm])
                    bs[i] = corr(A_[ii], P_[ii]) - corr(A_[ii], M_[ii])
                rec[f"lo_{L}"], rec[f"hi_{L}"] = np.percentile(bs, [2.5, 97.5])
            rows.append(rec)
C = pd.DataFrame(rows)
C.to_csv(OUT / "daycheck_calibration_stations.csv", index=False)
out = []
for var in ["pres", "wspd"]:
    d = C[C.variable == var]
    z0 = d[d.offset_h == 0].set_index("station").asym.abs()
    thr = pd.Series({s0: np.percentile(z0.drop(s0), 95) for s0 in z0.index})
    for h in H:
        dh = d[d.offset_h == h].set_index("station")
        r = dict(variable=var, offset_h=h)
        for L in BL:
            if h == 0:
                sig = (dh[f"lo_{L}"] > 0) | (dh[f"hi_{L}"] < 0)
            else:
                sig = ((dh[f"lo_{L}"] > 0) & (h > 0)) | ((dh[f"hi_{L}"] < 0) & (h < 0))
            r[f"block{L}"] = sig.mean()
        if h == 0:
            r["empirical"] = (dh.asym.abs() > thr).mean()
        else:
            r["empirical"] = ((np.sign(dh.asym) == np.sign(h)) & (dh.asym.abs() > thr)).mean()
        out.append(r)
pd.DataFrame(out).to_csv(OUT / "daycheck_calibration.csv", index=False)
print(pd.DataFrame(out).round(2).to_string())

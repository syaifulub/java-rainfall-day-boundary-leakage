# Manuscript figures for pipeline v5, drawn only from results.json and the exported tables
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.colors as mc
OUTD = Path("paper_outputs"); FD, TD = OUTD / "figs", OUTD / "tables"
RR = json.loads((OUTD / "results.json").read_text()); ST = pd.read_csv("station_wib/shap_stasiun.csv").set_index(["set", "prediktor"])
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.cal": "Liberation Sans", "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titlesize": 9})
N = {"tavg": r"$T_{\mathrm{avg}}$", "tmin": r"$T_{\min}$", "tmax": r"$T_{\max}$", "rhum": "RH", "wspd": "WS", "pres": "P", "latitude": "Latitude", "longitude": "Longitude",
     "elevation_m": "Elevation", "m_sin": r"$M^{\sin}$", "m_cos": r"$M^{\cos}$", "d_sin": r"$D^{\sin}$", "d_cos": r"$D^{\cos}$", "prcp": "R"}
nm = lambda f: N[f.split("__")[0]]
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]; H = ["", "///", "...", "xx"]
# vector PDF, at most 174 mm wide (double column of the journal); file names follow the numbering in the paper
NAMA = {"Fig1_map_cells": "Fig2", "Fig5_shift_by_set": "Fig5", "Fig7_dependence": "Fig6", "FigB1_abs_heatmap": "FigS1", "FigB2_same_heatmap": "FigS2", "Fig9_seasonal_extremes": "FigS3", "Fig6_folds": "FigS4", "Fig8_season": "FigS5", "FigB3_elevation": "FigS6", "Fig2_stageB_benchmark": "FigS7", "Fig4_share_heatmap": "FigS8"}
def save(fig, name):
    k = name.replace(".png", "")
    if k in NAMA: fig.savefig(FD / (NAMA[k] + ".pdf"))
    plt.close(fig)
coast = json.loads(Path("java_coast_ne10m.json").read_text())
# map
c = pd.read_csv(TD / "cells.csv"); st = pd.read_csv(TD / "era5_vs_station.csv")
fig, ax = plt.subplots(figsize=(6.75, 3.1)); ax.set_xlim(105, 115); ax.set_ylim(-9, -5.6); ax.set_aspect("equal")
for q in coast: ax.fill(*zip(*q), facecolor="0.95", edgecolor="0.45", linewidth=.5, zorder=0)
sc = ax.scatter(c.grid_lon, c.grid_lat, c=c.P99, s=62, marker="s", cmap="viridis_r", edgecolor="k", linewidth=.4, zorder=2)
xy = pd.read_csv("station_coords.csv"); ax.scatter(xy.lon, xy.lat, marker="^", s=24, color="#D55E00", edgecolor="w", linewidth=.5, zorder=3, label="Meteostat station (comparison)")
ax.scatter([], [], marker="s", s=50, facecolor="0.7", edgecolor="k", label="ERA5 grid cell (analysis unit)"); ax.legend(loc="lower left"); ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°)")
fig.colorbar(sc, ax=ax, shrink=.75, pad=.02, label="Wet-day P99 (mm)"); save(fig, "Fig1_map_cells.png")
# Stage B
S = RR["sets"]["LAG"]["stageB"]; base = {r["model"]: r["mean_PL"] for r in RR["baselines_B"]}; cl = lambda m: m.replace(" quantile", "")
a = pd.Series({cl(r["model"]): r["mean_PL"] for r in S["table_raw"]}); b = pd.Series({cl(r["model"]): r["mean_PL"] for r in S["table"]}); o = b.sort_values(ascending=False).index; y = np.arange(len(o))
fig, ax = plt.subplots(figsize=(6.75, 2.9)); ax.hlines(y, b[o], a[o], color=".75", lw=1.2, zorder=1); ax.scatter(a[o], y, facecolor="w", edgecolor=C[0], s=32, label="Raw", zorder=2); ax.scatter(b[o], y, marker="D", color=C[0], s=26, label="Calibrated + rearranged", zorder=3)
for k, ls, l in [("Climatology baseline", ":", "Climatology baseline"), ("Persistence baseline", "--", "Persistence baseline")]: ax.axvline(base[k], color="k", ls=ls, lw=1, label=l, zorder=0)
ax.set_yticks(y); ax.set_yticklabels(o); ax.set_xlabel("Mean pinball loss (mm); lower is better"); ax.margins(.04, .08); ax.legend(bbox_to_anchor=(.5, 1.02), loc="lower center", ncols=4); save(fig, "Fig2_stageB_benchmark.png")
# calibration
t = pd.DataFrame(RR["sets"]["LAG"]["calibration"]["table"]); fig, ax = plt.subplots(figsize=(3.6, 3.1)); ax.plot([.45, 1], [.45, 1], "--", color=".4", lw=1, label="Perfect calibration")
ax.plot(t.tau, t.raw_cov, "o-", color=C[1], mec="k", mew=.4, label="Raw LightGBM"); ax.plot(t.tau, t.cal_cov, "s-", color=C[0], label="Calibrated LightGBM"); ax.set_xlabel("Nominal quantile level"); ax.set_ylabel("Empirical coverage, 2025"); ax.legend(loc="upper left"); save(fig, "Fig3_calibration.png")
# heatmaps
def heat(s, key, k, lab, name, fmt):
    M = pd.DataFrame(RR["sets"][s]["shap"][key]) * k; M = M.loc[M["0.99"].sort_values(ascending=False).index]; fig, ax = plt.subplots(figsize=(4.4, 4)); im = ax.imshow(M.values, cmap="Blues", vmin=0, aspect="auto")
    ax.set_yticks(range(len(M))); ax.set_yticklabels([nm(f) for f in M.index]); ax.set_xticks(range(4)); ax.set_xticklabels([f"Q{float(q):.2f}" for q in M.columns])
    for i in range(len(M)):
        for j in range(4): ax.text(j, i, fmt.format(M.values[i, j]), ha="center", va="center", fontsize=8, color="w" if M.values[i, j] > .6 * M.values.max() else "k")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(length=0); fig.colorbar(im, label=lab, shrink=.8); save(fig, name)
heat("LAG", "share", 100, "Share of total mean |SHAP| (%)", "Fig4_share_heatmap.png", "{:.1f}"); heat("LAG", "mean_abs", 1, "Mean |SHAP| (mm)", "FigB1_abs_heatmap.png", "{:.2f}"); heat("SAME", "share", 100, "Share of total mean |SHAP| (%)", "FigB2_same_heatmap.png", "{:.1f}")
# shifts by set, with station-rainfall analysis
GV = {"rhum": ("RH", "RH"), "T_all": ("All temperature variables", "Suhu (3)"), "wspd": ("WS", "Angin"), "pres": ("P", "Tekanan"), "d_cos": (r"$D^{\cos}$", "D_cos"), "latitude": ("Latitude", "Lintang"), "longitude": ("Longitude", "Bujur"), "elevation_m": ("Elevation", "Elevasi")}
def shift(s, v):
    sh = pd.DataFrame(RR["sets"][s]["shap"]["share"]); ks = ("tavg", "tmin", "tmax") if v == "T_all" else (v,); f = [x for x in sh.index if x.split("__")[0] in ks]
    if not f: return np.nan, None
    return 100 * (sh.loc[f, "0.99"].sum() - sh.loc[f, "0.5"].sum()), RR["sets"][s].get("bootstrap", {}).get("T_all" if v == "T_all" else f[0], None)
def shift_st(s, v): x = ST.loc[(s, GV[v][1])]; return x.nilai, {"lo": x.bawah / 100, "hi": x.atas / 100}
rows = [("LAG (primary)", "LAG", 0), ("LAG_R", "LAG_R", 0), ("LAG_NOSPATIAL", "LAG_NOSPATIAL", 0), ("LAG_3D", "LAG_3D", 0), ("LAG2", "LAG2", 0), ("LAG_17H", "LAG_17H", 0), ("LAG_OV (overlap)", "LAG_OV", 0), ("SAME", "SAME", 0), ("13 sites, ERA5 rainfall", "ERA5-13 LAG", 1), ("13 sites, station rainfall", "Stasiun LAG", 2)]
fig, axs = plt.subplots(2, 4, figsize=(6.75, 5.0), sharey=True)
for ax, v in zip(axs.flat, GV):
    ax.axvline(0, color=".5", lw=.8); ax.axhline(7.5, color=".8", lw=.6)
    for i, (l, s, stn) in enumerate(rows):
        d, bt = shift_st(s, v) if stn else shift(s, v)
        if np.isnan(d): continue
        col = C[0] if i == 0 or stn == 1 else "#D55E00" if s == "SAME" else C[2] if stn else ".35"
        if bt: ax.plot([100 * bt["lo"], 100 * bt["hi"]], [i, i], color=col, lw=1.2)
        ax.plot(d, i, "s" if s == "SAME" else "^" if stn == 2 else "D" if stn else "o", color=col, ms=4.5)
    ax.set_title("$T$ (3 variables)" if v == "T_all" else GV[v][0]); ax.margins(y=.07)
for r in axs: r[0].set_yticks(range(len(rows))); r[0].set_yticklabels([r_[0] for r_ in rows])
axs[0, 0].invert_yaxis(); fig.supxlabel("Change in SHAP share from Q0.50 to Q0.99 (percentage points)", fontsize=9); fig.tight_layout(w_pad=.4); save(fig, "Fig5_shift_by_set.png")
# folds
V6 = ["rhum", "wspd", "pres", "tavg", "tmin", "tmax", "d_cos", "latitude"]; L = RR["sets"]["LAG"]; f2, f1 = pd.DataFrame(L["shap"]["share"]) * 100, pd.DataFrame(L["fold1_share"]) * 100; ix = [[f for f in f2.index if f.split("__")[0] == v][0] for v in V6]
fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.4), sharey=True)
for ax, q in zip(axs, ["0.5", "0.99"]):
    ax.bar(np.arange(8), f1.loc[ix, q], .38, color=C[0], edgecolor="k", linewidth=.4, label="Test year 2024"); ax.bar(np.arange(8) + .38, f2.loc[ix, q], .38, color=C[1], hatch="///", edgecolor="k", linewidth=.4, label="Test year 2025")
    ax.set_xticks(np.arange(8) + .19); ax.set_xticklabels([nm(v) for v in V6]); ax.set_title(f"Q{float(q):.2f}")
axs[0].set_ylabel("Share of mean |SHAP| (%)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", bbox_to_anchor=(.5, 1), ncols=2); fig.tight_layout(); save(fig, "Fig6_folds.png")
# dependence
D = L["shap"]["dependence_q99"]; fig, axs = plt.subplots(1, 4, figsize=(6.75, 2.1), sharey=True)
for ax, k, l in zip(axs, ["rhum__s", "wspd__s", "pres__s", "tmax__s"], ["RH (%)", "WS (km/h)", "P (hPa)", r"$T_{\max}$ (°C)"]):
    d = pd.DataFrame(D[k]); ax.axhline(0, color=".5", lw=.8); ax.plot(d.x_mean, d.phi_mean, "o-", color=C[0], ms=3.5, lw=1.2); ax.set_xlabel(l); ax.xaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
axs[0].set_ylabel("Mean SHAP at Q0.99 (mm)"); fig.tight_layout(); save(fig, "Fig7_dependence.png")
def bars(M, name, leg):
    fig, ax = plt.subplots(figsize=(6.75, 2.6)); w = .82 / M.shape[1]
    for k, g in enumerate(M): ax.bar(np.arange(len(M)) + k * w, M[g], w, color=C[k], hatch=H[k], edgecolor="k", linewidth=.4, label=leg[k])
    ax.set_xticks(np.arange(len(M)) + w * (M.shape[1] - 1) / 2); ax.set_xticklabels([nm(f) for f in M.index]); ax.set_ylabel("Mean |SHAP| at Q0.99 (mm)"); ax.legend(bbox_to_anchor=(.5, 1), loc="lower center", ncols=4); save(fig, name)
bars(pd.DataFrame(L["shap"]["season_q99"])[["DJF", "MAM", "JJA", "SON"]], "Fig8_season.png", ["DJF", "MAM", "JJA", "SON"]); er = L["shap"]["elev_ranges"]
bars(pd.DataFrame(L["shap"]["elev_q99"])[["low", "middle", "high"]], "FigB3_elevation.png", [f"{k.capitalize()} ({er[k]['min']:.0f}–{er[k]['max']:.0f} m)" for k in ("low", "middle", "high")])
se = pd.DataFrame(RR["seasonal"]).T.loc[["DJF", "MAM", "JJA", "SON"]].astype(float); fig, ax = plt.subplots(figsize=(3.6, 2.7)); ax.plot(se.index, se.P99, "s-", color=C[0], label="P99"); ax.plot(se.index, se.P95, "o--", color=C[1], mec="k", mew=.4, label="P95"); ax.set_ylim(0, se.P99.max() * 1.12); ax.set_ylabel("Wet-day rainfall (mm)"); ax.legend(loc="lower right", ncols=2); save(fig, "Fig9_seasonal_extremes.png")
print("figures done")

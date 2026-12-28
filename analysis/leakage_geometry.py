"""Geometric model of day-boundary leakage (Section 4.1, Table S20, Fig. S9).

If a 24-h predictor window ending e hours after local midnight of the target
day gains skill at a rate a per hour while it ends before the target day, and
at a rate kappa*a per hour while it overlaps the target day, then for an
overlap of o hours the leakage share is

    L(o) = kappa*o / (kappa*o + 24 - o),     with L(o) = o/24 when kappa = 1.

The script estimates kappa from the hourly skill curve (window ends -21 to +7 h,
hourly_results/skor_era5_land.json), tests the constant-rate assumption on the
54 robustness configurations (wib_results/tabel_ketahanan.csv) by predicting
L from the -7..+7 h segment alone (with a permutation null), and draws Fig. S9.

Usage: python leakage_geometry.py [output folder for the figure]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_TAB = HERE / "paper_outputs" / "tables"
O = 7                     # overlap hours in Java (UTC+7)
FLOOR = O / 24


def share(kappa, o):
    return kappa * o / (kappa * o + 24 - o)


def hourly_case(n_boot=10000, seed=42):
    """Leakage share and kappa for the main configuration, month bootstrap."""
    R = json.load(open(HERE / "hourly_results" / "skor_era5_land.json"))
    E, seeds = [-21, -17, -14, -7, 0, 7], [42, 1, 2, 3, 4]
    M = {e: np.mean([R[f"{e}|{s}"]["bulan"] for s in seeds], 0) for e in E}   # 12 months x (PL, F1, Brier)
    ix = np.random.default_rng(seed).integers(0, 12, (n_boot, 12))
    rows = []
    for j, (name, sign) in enumerate((("Pinball", 1), ("F1", -1), ("Brier", 1))):
        def est(S):
            g = lambda a, b: sign * (S[a] - S[b])
            r17, r7, ro = g(-17, 0) / 17, g(-7, 0) / 7, g(0, 7) / 7
            k7 = ro / r7
            return dict(L=g(0, 7) / g(-17, 7), kappa=ro / r17, kappa7=k7, L_pred=share(k7, O), rate_ratio=r7 / r17)
        point = est({e: M[e][:, j].mean() for e in E})
        boot = est({e: M[e][ix, j].mean(-1) for e in E})
        for k, val in point.items():
            lo, hi = np.percentile(boot[k], [2.5, 97.5])
            rows.append(dict(score=name, quantity=k, value=val, lower=lo, upper=hi))
    # curvature of the pinball-loss curve before the boundary (e = -21..0)
    x = np.array(E[:5], float)
    quad = lambda i: np.polyfit(x, [M[e][i, 0].mean() for e in E[:5]], 2)[0]
    q = np.array([quad(i) for i in ix[:2000]])
    rows.append(dict(score="Pinball", quantity="quadratic_coef_pre_boundary",
                     value=np.polyfit(x, [M[e][:, 0].mean() for e in E[:5]], 2)[0],
                     lower=np.percentile(q, 2.5), upper=np.percentile(q, 97.5)))
    return pd.DataFrame(rows)


def robustness_configs():
    t = pd.read_csv(HERE / "wib_results" / "tabel_ketahanan.csv")
    t["L"] = t.porsi / 100
    legit17 = t.kenaikan - t.kebocoran          # G(-17 -> 0)
    legit7 = t.kebocoran - t.lonjakan           # G(-7 -> 0)
    r17, r7, ro = legit17 / 17, legit7 / 7, t.kebocoran / 7
    t["kappa"], t["kappa7"], t["rate_ratio"] = ro / r17, ro / r7, r7 / r17
    t["L_pred"] = share(t.kappa7, O)
    t["L_lower"], t["L_upper"] = t.porsi_bawah / 100, t.porsi_atas / 100
    return t[["respons", "model", "uji", "skor", "L", "L_lower", "L_upper", "kappa", "kappa7", "L_pred", "rate_ratio"]]


def summary(t):
    rows = []
    for sk in ["Pinball", "F1", "Brier", "all"]:
        u = t if sk == "all" else t[t.skor == sk]
        rows.append(dict(score=sk, n=len(u), L_min=u.L.min(), L_max=u.L.max(),
                         kappa_median=u.kappa.median(), kappa_min=u.kappa.min(), kappa_max=u.kappa.max(),
                         n_L_at_or_above_floor=int((u.L >= FLOOR).sum()),
                         n_lowerCI_above_floor=int((u.L_lower >= FLOOR).sum()),
                         n_upperCI_below_floor=int((u.L_upper < FLOOR).sum()),
                         rate_ratio_median=u.rate_ratio.median(),
                         r_pred_obs=np.corrcoef(u.L_pred, u.L)[0, 1],
                         median_abs_error=(u.L_pred - u.L).abs().median(),
                         mean_error=(u.L_pred - u.L).mean()))
    return pd.DataFrame(rows)


def null_test(t, n_perm=10000, seed=42):
    """Permutation null for the agreement of predicted and observed L.

    Predicted and observed L share G(0 -> 7), so they correlate even if the
    constant-rate assumption is wrong. G(-7 -> 0) is shuffled among the
    configurations of the same score, which keeps the shared numerator and
    breaks only the link that the model asserts.
    """
    tab = pd.read_csv(HERE / "wib_results" / "tabel_ketahanan.csv")
    g07 = tab.kebocoran.values
    g70 = (tab.kebocoran - tab.lonjakan).values
    L = tab.porsi.values / 100
    sk = tab.skor.values

    def pred(g):
        return share(g07 / g, O)

    obs_r = np.corrcoef(pred(g70), L)[0, 1]
    obs_e = np.median(np.abs(pred(g70) - L))
    rng = np.random.default_rng(seed)
    rs, es = np.empty(n_perm), np.empty(n_perm)
    for i in range(n_perm):
        g = g70.copy()
        for s in np.unique(sk):
            idx = np.where(sk == s)[0]
            g[idx] = g70[rng.permutation(idx)]
        rs[i] = np.corrcoef(pred(g), L)[0, 1]
        es[i] = np.median(np.abs(pred(g) - L))
    rr = t.rate_ratio.values
    return pd.DataFrame([
        dict(quantity="r_pred_obs", observed=obs_r, null_median=np.median(rs),
             null_lower=np.percentile(rs, 2.5), null_upper=np.percentile(rs, 97.5),
             p=((rs >= obs_r).sum() + 1) / (n_perm + 1)),
        dict(quantity="median_abs_error", observed=obs_e, null_median=np.median(es),
             null_lower=np.percentile(es, 2.5), null_upper=np.percentile(es, 97.5),
             p=((es <= obs_e).sum() + 1) / (n_perm + 1)),
        dict(quantity="rate_ratio_geometric_mean", observed=np.exp(np.log(rr).mean()), null_median=1.0,
             null_lower=np.percentile(rr, 25), null_upper=np.percentile(rr, 75), p=np.nan),
    ])


def figure(h, t, nl):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
    col = {"Pinball": "#0072B2", "Brier": "#D55E00", "F1": "#009E73"}
    mk = {"Pinball": "o", "Brier": "s", "F1": "^"}
    ls = {"Pinball": "-", "Brier": "--", "F1": ":"}
    lab = {"Pinball": "Pinball loss", "Brier": "Brier", "F1": "F1"}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained", gridspec_kw={"width_ratios": [1.25, 0.8, 1]})
    a = ax[0]
    o = np.linspace(0, 12, 121)
    a.plot(o, o / 24, color="k", lw=1.2, label=r"Floor ($\kappa=1$): $o/24$")
    for sk in ["Pinball", "Brier", "F1"]:
        g = h[(h.score == sk) & (h.quantity == "kappa")].iloc[0]
        a.fill_between(o, share(g.lower, o), share(g.upper, o), color=col[sk], alpha=0.15, lw=0)
        a.plot(o, share(g.value, o), color=col[sk], ls=ls[sk], lw=1.2, label=f"{lab[sk]}, $\\kappa$ = {g.value:.1f}")
        Lg = h[(h.score == sk) & (h.quantity == "L")].iloc[0]
        a.errorbar(O, Lg.value, yerr=[[Lg.value - Lg.lower], [Lg.upper - Lg.value]], fmt=mk[sk], color=col[sk],
                   ms=4.5, capsize=2, lw=1, zorder=5)
    a.axvline(O, color="#999999", lw=0.8, ls=(0, (2, 2)), zorder=0)
    a.set_xlim(0, 12); a.set_ylim(0, 1); a.set_xticks([0, 3, 6, 9, 12])
    a.grid(axis="y", color="#E5E5E5", lw=0.6, zorder=0)
    a.set_xlabel("Overlap with the target day, o (h)")
    a.set_ylabel("Leakage share of apparent gain, L")
    a.legend(loc="upper left", handlelength=2.4)
    a.text(-0.2, 1.03, "a", transform=a.transAxes, fontweight="bold", fontsize=9)
    b = ax[1]
    b.axhline(1, color="k", lw=0.8, zorder=1)
    for i, sk in enumerate(["Pinball", "Brier", "F1"]):
        u = np.sort(t[t.skor == sk].rate_ratio.values)
        x = i + np.linspace(-0.25, 0.25, len(u))
        b.scatter(x, u, s=12, marker=mk[sk], facecolor="white", edgecolor=col[sk], lw=0.9, zorder=3)
        b.plot([i - 0.32, i + 0.32], [np.median(u)] * 2, color=col[sk], lw=2, zorder=4)
    b.set_yscale("log"); b.set_ylim(0.4, 2.5)
    b.set_yticks([0.5, 0.75, 1, 1.5, 2]); b.set_yticklabels(["0.5", "0.75", "1", "1.5", "2"])
    b.minorticks_off()
    b.set_xticks([0, 1, 2]); b.set_xticklabels(["Pinball\nloss", "Brier", "F1"]); b.set_xlim(-0.5, 2.5)
    b.grid(axis="y", color="#E5E5E5", lw=0.6, zorder=0)
    b.set_ylabel("Gain per hour, $-7$ to 0 h, over $-17$ to 0 h")
    b.text(-0.32, 1.03, "b", transform=b.transAxes, fontweight="bold", fontsize=9)
    c = ax[2]
    c.plot([0, 1], [0, 1], color="#999999", lw=0.8, zorder=0)
    for sk in ["Pinball", "Brier", "F1"]:
        u = t[t.skor == sk]
        c.scatter(u.L_pred, u.L, s=14, marker=mk[sk], facecolor="white", edgecolor=col[sk], lw=0.9,
                  label=f"{lab[sk]} (n = {len(u)})", zorder=3)
    c.axhline(FLOOR, color="k", lw=0.8, ls=(0, (4, 2)), zorder=1)
    c.text(0.89, FLOOR + 0.012, "7/24", fontsize=7, ha="right", va="bottom")
    r = nl[nl.quantity == "r_pred_obs"].iloc[0]
    c.text(0.89, 0.13, f"r = {r.observed:.2f}\nshuffled: {r.null_lower:.2f}\u2013{r.null_upper:.2f}",
           fontsize=7, ha="right", va="bottom")
    c.set_xlim(0.1, 0.9); c.set_ylim(0.1, 0.9)
    c.set_xticks([0.2, 0.4, 0.6, 0.8]); c.set_yticks([0.2, 0.4, 0.6, 0.8])
    c.grid(color="#E5E5E5", lw=0.6, zorder=0)
    c.set_xlabel(r"L predicted, $-7$ to $+7$ h only")
    c.set_ylabel("L observed")
    c.legend(loc="upper left")
    c.text(-0.24, 1.03, "c", transform=c.transAxes, fontweight="bold", fontsize=9)
    return fig


def main(fig_dir=None):
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    h = hourly_case()
    t = robustness_configs()
    s = summary(t)
    h.to_csv(OUT_TAB / "leakage_geometry_hourly.csv", index=False)
    t.to_csv(OUT_TAB / "leakage_geometry_configs.csv", index=False)
    s.to_csv(OUT_TAB / "leakage_geometry_summary.csv", index=False)
    nl = null_test(t)
    nl.to_csv(OUT_TAB / "leakage_geometry_null.csv", index=False)
    fig = figure(h, t, nl)
    if fig_dir is not None:
        Path(fig_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(fig_dir) / "FigS9_leakage_geometry.pdf")
    return h, t, s, nl, fig


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "paper_outputs" / "figs")

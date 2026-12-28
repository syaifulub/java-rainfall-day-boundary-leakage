"""Fig. 4: verification of the lagged-correlation check with synthetic shifts.

Reads paper_outputs/tables/daycheck_verification.csv and daycheck_calibration.csv
(written by daycheck_verification.py) and paper_outputs/tables/day_alignment.csv (Table 3),
and writes paper_outputs/figs/Fig4.pdf.

(a) Mean asymmetry r(+1) - r(-1) over 13 stations against the synthetic shift of the day end,
    with 95% station-bootstrap bands; black symbols: asymmetries of the UTC-day file (Table 3).
(b) Stations at which the shift was detected with the leave-one-station-out threshold
    (solid) and with a month-block bootstrap interval that excludes zero (dashed);
    open symbols at 0 h: false alarms.

Usage: python plot_daycheck_verification.py   (from the analysis folder)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
TAB = HERE / "paper_outputs" / "tables"
FIG = HERE / "paper_outputs" / "figs"

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})


def main():
    S = pd.read_csv(TAB / "daycheck_verification.csv")
    R = pd.read_csv(TAB / "daycheck_calibration.csv")
    al = pd.read_csv(TAB / "day_alignment.csv").set_index("v")
    obs = {lab: al.loc[v, "1"] - al.loc[v, "-1"] for v, lab in
           [("tmin", "Tmin"), ("tavg", "Tavg"), ("tmax", "Tmax"), ("rhum", "RH")] if v in al.index}
    C = {"pres": ("#0072B2", "o", "Pressure"), "wspd": ("#D55E00", "s", "Wind speed")}

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6), layout="constrained")
    for v, (col, mk, lab) in C.items():
        s = S[S.variable == v]
        a.fill_between(s.offset_h, s.lo, s.hi, color=col, alpha=0.25, lw=0)
        a.plot(s.offset_h, s.mean_asym, color=col, marker=mk, ms=3, lw=1, label=lab)
        r = R[R.variable == v]
        rr = r[r.offset_h != 0]
        b.plot(rr.offset_h, 100 * rr.empirical, color=col, marker=mk, ms=3, lw=1)
        b.plot(rr.offset_h, 100 * rr.block1, color=col, lw=0.8, ls="--", alpha=0.7)
        b.plot([0], [100 * r[r.offset_h == 0].empirical.iloc[0]], marker=mk, mfc="white", mec=col, ms=5, ls="none")
    for (k, val), m, dx in zip(obs.items(), ["^", "v", "D", "P"], [0, 0, -0.6, 0.6]):
        a.plot(7 + dx, val, marker=m, color="k", ms=4, ls="none", label=f"{k}, UTC file")
    a.axhline(0, color="0.6", lw=0.6)
    a.axvline(0, color="0.6", lw=0.6)
    a.set_xlabel("Synthetic shift of the day end (h)")
    a.set_ylabel("Asymmetry $r(+1)-r(-1)$")
    a.set_xticks([-12, -7, 0, 7, 12])
    a.legend(loc="upper left", handlelength=1.5, borderaxespad=0.2)
    b.set_xlabel("Synthetic shift of the day end (h)")
    b.set_ylabel("Stations with shift detected (%)")
    b.set_xticks([-12, -7, 0, 7, 12])
    b.set_ylim(-3, 105)
    b.annotate("false alarms at 0 h", xy=(-0.3, 8), xytext=(-11.5, 8), fontsize=7,
               arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"), va="center")
    b.legend(handles=[Line2D([], [], color="0.2", lw=1, label="calibrated"),
                      Line2D([], [], color="0.2", lw=0.8, ls="--", label="month\nbootstrap")],
             loc="lower left", bbox_to_anchor=(0.0, 0.28), handlelength=1.8, borderaxespad=0.3)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=9)
        ax.margins(x=0.04)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "Fig4.pdf")
    return fig


if __name__ == "__main__":
    main()

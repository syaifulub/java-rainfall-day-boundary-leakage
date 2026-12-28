# Paired month-block bootstrap of SHAP shares for the day-boundary leakage.
# LAG_17H and LAG_OV come from the daily ERA5-Land file (UTC days dated t-2 and t-1); LAG uses the draws of the primary analysis.
# Month resamples are identical to those of pipeline_v5.py (same rows, same order, seed 42), so differences between sets are paired.
import sys, time, json, numpy as np, pandas as pd, warnings
from pathlib import Path
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
warnings.filterwarnings("ignore")
DATA, HASIL, LAGDRAWS = sys.argv[1:4]; SEED, B, SHAP_N = 42, 300, 3000; OUT = Path("."); STATIC = ["latitude", "longitude", "elevation_m"]; CAL = ["m_sin", "m_cos", "d_sin", "d_cos"]
def make_lgbm(tau): return LGBMRegressor(objective="quantile", alpha=tau, random_state=SEED, verbose=-1, n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
import ctypes, re, subprocess as _sp, tempfile
_CSRC = r"""
#include <stdlib.h>
#include <string.h>
/* exact path-dependent TreeSHAP, one leaf at a time; contributions memoised by the set of satisfied features */
int treeshap(int nt,const int*nl,const int*sf,const double*th,const int*lc,const int*rc,const double*lv,const double*lcnt,const double*icnt,
             int n,int p,const double*X,double*phi){
  double*memo=malloc(sizeof(double)*(1<<14)*14); int*stamp=calloc(1<<14,sizeof(int)); int st=0; unsigned char*go=malloc((size_t)n*1024);
  if(!memo||!stamp||!go) return 1;
  for(int t=0;t<nt;t++){
    int L=nl[t],I=L-1; if(L<2) continue; if(I>1024||p>14) return 2;
    for(int k=0;k<I;k++){const double*c=X+sf[k]; double h=th[k]; unsigned char*g=go+(size_t)k*n; for(int i=0;i<n;i++) g[i]=c[(size_t)i*p]<=h;}
    int stackn[2048],par[2048],dirp[2048]; int parI[1024],dI[1024],parL[1025],dL[1025]; parI[0]=-1;dI[0]=0;
    for(int k=0;k<I;k++){ if(lc[k]>=0){parI[lc[k]]=k;dI[lc[k]]=1;} else {parL[~lc[k]]=k;dL[~lc[k]]=1;}
                          if(rc[k]>=0){parI[rc[k]]=k;dI[rc[k]]=0;} else {parL[~rc[k]]=k;dL[~rc[k]]=0;} }
    for(int l=0;l<L;l++){
      int feat[14],d=0,np=0; double z[14]; const unsigned char*pg[1024]; int pd[1024],pf[1024]; int node=parL[l],dir=dL[l]; double cov=lcnt[l];
      while(node>=0){ double r=cov/icnt[node]; int f=sf[node],j; for(j=0;j<d;j++) if(feat[j]==f) break; if(j==d){feat[d]=f;z[d]=1;d++;} z[j]*=r;
        pg[np]=go+(size_t)node*n;pd[np]=dir;pf[np]=j;np++; cov=icnt[node]; dir=dI[node]; node=parI[node]; }
      st++; double w[14]; /* s!(d-1-s)!/d! */
      for(int s=0;s<d;s++){double v=1.0/d; for(int q=1;q<=s;q++) v*=(double)q/(d-q); w[s]=v;}
      for(int i=0;i<n;i++){
        unsigned m=(1u<<d)-1; for(int q=0;q<np;q++) m&=~((unsigned)(pg[q][i]!=pd[q])<<pf[q]);
        double*M=memo+(size_t)m*14;
        if(stamp[m]!=st){ stamp[m]=st;
          for(int j=0;j<d;j++){ double c[14]={1}; int deg=0; for(int q=0;q<d;q++) if(q!=j){ double o=(m>>q)&1; for(int s=deg+1;s>0;s--) c[s]=(s<=deg?c[s]*z[q]:0)+c[s-1]*o; c[0]*=z[q]; deg++; }
            double a=0; for(int s=0;s<d;s++) a+=c[s]*w[s]; M[j]=a*(((m>>j)&1)-z[j])*lv[l]; } }
        double*P=phi+(size_t)i*p; for(int j=0;j<d;j++) P[feat[j]]+=M[j];
      }
    }
  }
  free(memo);free(stamp);free(go); return 0; }
"""
def _build():
    try:
        d_ = Path(tempfile.mkdtemp()); (d_ / "ts.c").write_text(_CSRC)
        _sp.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(d_ / "ts.c"), "-o", str(d_ / "ts.so")], check=True, capture_output=True)
        return ctypes.CDLL(str(d_ / "ts.so"))
    except Exception as e:
        print("Kompilasi C gagal, memakai TreeSHAP bawaan LightGBM:", type(e).__name__); return None
_TS = _build()

def tree_shap_fast(model, X):
    """Exact path-dependent TreeSHAP for a LightGBM regressor without missing values (checked against pred_contrib)."""
    if _TS is None:
        return np.asarray(model.predict(X, pred_contrib=True))[:, :-1]
    X = np.ascontiguousarray(X, dtype=np.float64); assert not np.isnan(X).any()
    A = {k: [] for k in ["split_feature", "threshold", "left_child", "right_child", "leaf_value", "leaf_count", "internal_count"]}; nl = []
    for blk in model.booster_.model_to_string().split("\nTree=")[1:]:
        d_ = dict(l_.split("=", 1) for l_ in blk.split("\n") if "=" in l_)
        n_ = int(d_["num_leaves"])
        if n_ < 2:
            continue
        assert int(d_["num_cat"]) == 0; nl.append(n_)
        for k in A:
            A[k].append(np.array(d_[k].split(), dtype=np.int32 if k in ("split_feature", "left_child", "right_child") else np.float64))
    phi = np.zeros(X.shape); ip = ctypes.POINTER(ctypes.c_int); dp = ctypes.POINTER(ctypes.c_double)
    # per-tree calls keep the offsets simple
    for t in range(len(nl)):
        a_ = [A[k][t] for k in A]
        rc_ = _TS.treeshap(1, np.array([nl[t]], np.int32).ctypes.data_as(ip), a_[0].ctypes.data_as(ip), a_[1].ctypes.data_as(dp), a_[2].ctypes.data_as(ip),
                           a_[3].ctypes.data_as(ip), a_[4].ctypes.data_as(dp), a_[5].ctypes.data_as(dp), a_[6].ctypes.data_as(dp),
                           X.shape[0], X.shape[1], X.ctypes.data_as(dp), phi.ctypes.data_as(dp))
        assert rc_ == 0
    return phi

d = pd.read_csv(DATA, parse_dates=["date"]); m, h = d.date.dt.month, d.date.dt.dayofyear
d["m_sin"], d["m_cos"], d["d_sin"], d["d_cos"] = np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12), np.sin(2*np.pi*h/365.25), np.cos(2*np.pi*h/365.25)
w = d[d.wet == 1].copy(); tr = w[w.year.isin([2021, 2022, 2023])]; sub = w[w.year == 2025].sample(SHAP_N, random_state=SEED).sort_index(); print(len(tr), len(w[w.year == 2025]))
MET = ["tavg", "tmin", "tmax", "rhum", "wspd", "pres"]
gt = {k: np.flatnonzero(tr.ym.values == k) for k in np.unique(tr.ym)}; gs = {k: np.flatnonzero(sub.ym.values == k) for k in np.unique(sub.ym)}
kt, ks = np.array(list(gt)), np.array(list(gs)); rg = np.random.default_rng(SEED); dr = [(rg.choice(kt, len(kt)), rg.choice(ks, len(ks))) for _ in range(B)]
R = json.load(open(HASIL))["sets"]
def jalan(nama, akh):
    F = [c + akh for c in MET] + STATIC + CAL; X, y, Xs = tr[F].values.astype(float), tr.prcp.values, sub[F].values.astype(float)
    p = [];
    for t in (.5, .99):
        a = np.abs(tree_shap_fast(make_lgbm(t).fit(X, y), Xs)).sum(0); p.append(a / a.sum())
    r = np.array([list(R[nama]["shap"]["share"][q].values()) for q in ("0.5", "0.99")]); print(nama, "largest difference from the published shares (points): %.2f" % (100 * np.abs(p - r).max()), flush=True)
    ck = Path(f"boot_{nama}"); ck.mkdir(exist_ok=True)
    def satu(b):
        f = ck / f"{b:04d}.npy"
        if f.exists(): return np.load(f)
        i = np.concatenate([gt[k] for k in dr[b][0]]); u, c = np.unique(np.concatenate([gs[k] for k in dr[b][1]]), return_counts=True); o = []
        for t in (.5, .99):
            a = (np.abs(tree_shap_fast(make_lgbm(t).set_params(n_jobs=1).fit(X[i], y[i]), Xs[u])) * c[:, None]).sum(0); o.append(a / a.sum())
        np.save(f, np.array(o)); return np.array(o)
    t0 = time.time(); A = np.array(Parallel(n_jobs=-1, prefer="threads")(delayed(satu)(b) for b in range(B))); print(nama, "%.1f min" % ((time.time() - t0) / 60), flush=True); return A
A = {"LAG_17H": jalan("LAG_17H", "__s"), "LAG_OV": jalan("LAG_OV", "__o")}; z = np.load(LAGDRAWS); A["LAG"] = np.stack([z["s50"], z["s99"]], 1)
np.savez_compressed("leak_shap_draws.npz", **A)
G = {"RH": [3], "T_avg": [0], "T_min": [1], "T_max": [2], "Temperature": [0, 1, 2], "Wind": [4], "Pressure": [5], "Latitude": [6], "Location": [6, 7, 8], "D_cos": [12], "Calendar": [9, 10, 11, 12]}; rows = []
P = {k: np.array([list(R[k]["shap"]["share"][q].values()) for q in ("0.5", "0.99")]) for k in A}
for a, b, n in (("LAG", "LAG_OV", "leakage 0 to +7 h"), ("LAG_17H", "LAG", "admissible -17 to 0 h")):
    for q, s in enumerate(("Q0.50", "Q0.99")):
        for g, ix in G.items():
            v = 100 * (A[b][:, q, ix].sum(1) - A[a][:, q, ix].sum(1)); x0, x1 = 100 * P[a][q, ix].sum(), 100 * P[b][q, ix].sum(); rat = A[b][:, q, ix].sum(1) / A[a][:, q, ix].sum(1)
            rows.append(dict(step=n, quantile=s, predictor=g, before=x0, after=x1, change=x1 - x0, lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), P_pos=(v > 0).mean(), boot_mean=v.mean(), ratio=x1 / x0, ratio_lo=np.percentile(rat, 2.5), ratio_hi=np.percentile(rat, 97.5)))
T = pd.DataFrame(rows); T.to_csv("leak_shap_bootstrap.csv", index=False); pd.set_option("display.width", 200); print(T.round(2).to_string())
for g, ix in (("Wind", [4]), ("Latitude", [6]), ("D_cos", [12])): print("pairing check, correlation of LAG and LAG_OV draws,", g, np.round(np.corrcoef(A["LAG"][:, 0, ix].sum(1), A["LAG_OV"][:, 0, ix].sum(1))[0, 1], 2), "shuffled", np.round(np.corrcoef(A["LAG"][:, 0, ix].sum(1), np.roll(A["LAG_OV"][:, 0, ix].sum(1), 1))[0, 1], 2))

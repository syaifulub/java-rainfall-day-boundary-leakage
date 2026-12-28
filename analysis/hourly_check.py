import json,numpy as np,sys
from scipy import stats
D=sys.argv[1] if len(sys.argv)>1 else 'hourly_results'
R=json.load(open(D+'/skor_era5_land.json')); S=json.load(open(D+'/shap_era5_land.json')); E=[-21,-17,-14,-7,0,7]; sd=[42,1,2,3,4]
M={e:np.mean([R[f'{e}|{s}']['bulan'] for s in sd],0) for e in E}; P={e:np.mean([R[f'{e}|{s}']['gabung'] for s in sd],0) for e in E}
ix=np.random.default_rng(42).integers(0,12,(10000,12)); ci=lambda x:np.percentile(x,[2.5,97.5]).tolist(); out={'pool':{str(e):P[e].tolist() for e in E}}
for j,(n,t) in enumerate((('PL',1),('F1',-1),('Brier',1))):
    g=lambda a,b:t*(M[a][:,j]-M[b][:,j]); o={}
    for k,x in dict(total=g(-17,7),leak=g(0,7),legit7=g(-7,0),jump=g(0,7)-g(-7,0),placebo=g(-7,0)-g(-14,-7),legit17=g(-17,0)).items(): o[k]=[float(x.mean()),*ci(x[ix].mean(1)),float(stats.wilcoxon(x).pvalue),int((x>0).sum())]
    o['share']=[float(100*g(0,7).mean()/g(-17,7).mean()),*ci(100*g(0,7)[ix].mean(1)/g(-17,7)[ix].mean(1))]; out[n]=o
    ps=[t*(R[f'0|{s}']['gabung'][j]-R[f'7|{s}']['gabung'][j]) for s in sd]; o['seed_gain']=ps
q={e:[np.mean([S[f'{e}|{s}'][c] for s in sd[:3]],0) for c in('rh','tot')] for e in(-17,-7,0,7)}
f=lambda e,i=np.arange(12):100*q[e][0][i].sum(-1)/q[e][1][i].sum(-1)
out['shap']={str(e):float(f(e)) for e in q}
for a,b in((-17,0),(-17,-7),(-7,0),(0,7)): out[f'shap_{a}_{b}']=[float(f(b)-f(a)),*ci(f(b,ix)-f(a,ix))]
x=(f(7,ix)-f(0,ix))-(f(0,ix)-f(-7,ix)); out['shap_jump']=[float(f(7)-2*f(0)+f(-7)),*ci(x)]
json.dump(out,open(D+'/hourly_summary.json','w'),indent=1)
for k,v in out.items(): print(k,{a:np.round(b,4).tolist() for a,b in v.items()} if isinstance(v,dict) else np.round(v,2).tolist())

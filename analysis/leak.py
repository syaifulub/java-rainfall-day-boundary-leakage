import re,json,numpy as np,pandas as pd,warnings,glob; warnings.filterwarnings('ignore')
from lightgbm import LGBMRegressor,LGBMClassifier
from sklearn.metrics import f1_score,brier_score_loss
TAUS=[.5,.75,.9,.95,.99]; C=json.load(open('paper_outputs/results.json'))['config']
SEEDS=[42,1,2,3,4]
def feats_cal(d):
    m,q=d.date.dt.month,d.date.dt.dayofyear; d['m_sin'],d['m_cos'],d['d_sin'],d['d_cos']=np.sin(2*np.pi*m/12),np.cos(2*np.pi*m/12),np.sin(2*np.pi*q/365.25),np.cos(2*np.pi*q/365.25); d['year']=d.date.dt.year; d['ym']=m; d['wet']=(d.prcp>=1).astype(int); return d
def fit_eval(d,F,seeds=SEEDS):
    """month table: mean pinball (cal+rearranged) and F1, Brier, averaged over seeds; also pooled PL per tau"""
    tr,va,te=[d[d.year.isin(y)] for y in ([2021,2022,2023],[2024],[2025])]; out=[];pool=[]
    trw,vaw,tew=[x[x.wet==1] for x in(tr,va,te)]
    for s in seeds:
        m=LGBMClassifier(random_state=s,verbose=-1,**C['A']['LightGBM']).fit(tr[F].values,tr.wet); pv,pt=m.predict_proba(va[F].values)[:,1],m.predict_proba(te[F].values)[:,1]
        g=np.linspace(.05,.95,181); th=g[np.argmax([f1_score(va.wet,pv>=x) for x in g])]; yh=pt>=th
        P=[]
        for t in TAUS:
            r=LGBMRegressor(objective='quantile',alpha=t,random_state=s,verbose=-1,**C['B']['LightGBM']).fit(trw[F].values,trw.prcp); P.append(r.predict(tew[F].values)+np.quantile(vaw.prcp-r.predict(vaw[F].values),t))
        P=np.sort(np.array(P),0); y=tew.prcp.values; L=np.array([np.maximum(t*(y-p),(t-1)*(y-p)) for t,p in zip(TAUS,P)])
        out.append(pd.DataFrame({'PL':pd.Series(L.mean(0)).groupby(tew.ym.values).mean(),'F1':[f1_score(te.wet[te.ym==k],yh[(te.ym==k).values]) for k in range(1,13)],'Brier':[brier_score_loss(te.wet[te.ym==k],pt[(te.ym==k).values]) for k in range(1,13)]},index=range(1,13)))
        pool.append([L.mean(),f1_score(te.wet,yh),brier_score_loss(te.wet,pt)]+L.mean(1).tolist())
    return sum(out)/len(out),np.mean(pool,0),np.std(pool,0)

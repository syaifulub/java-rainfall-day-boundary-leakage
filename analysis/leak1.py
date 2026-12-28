exec(open('leak.py').read())
# A: timing ladder for T and RH, 86 cells; wind and pressure fixed at t-1
d=pd.read_csv('paper_outputs/java_era5_daily_2021_2025_analysis.csv.gz',parse_dates=['date']).sort_values(['station_id','date']); g=d.groupby('station_id')
T=['tavg','tmin','tmax','rhum']; 
for k in (0,1,2,3,4):
    for c in T: d[f'{c}_{k}']=g[c].shift(k) if k else d[c]
d['wspd_1'],d['pres_1']=g.wspd.shift(1),g.pres.shift(1); d=feats_cal(d); d=d[d.date>='2021-01-09']
base=['wspd_1','pres_1','latitude','longitude','elevation_m','m_sin','m_cos','d_sin','d_cos']; R={}
for k in (4,3,2,1,0,None):
    F=([f'{c}_{k}' for c in T] if k is not None else [])+base; m,p,s=fit_eval(d,F); R[str(k)]={'month':m.to_dict(),'pool':p.tolist(),'sd':s.tolist()}; print(k,p.round(4),s[:3].round(4),flush=True); json.dump(R,open('leak1.json','w'))

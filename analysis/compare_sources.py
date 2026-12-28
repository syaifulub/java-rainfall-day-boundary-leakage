# Table 2 (day alignment) and Table 3 (ERA5 vs stations); isolated-event check
import pandas as pd,glob,numpy as np
d=pd.concat([pd.read_csv(f,parse_dates=['time']) for f in sorted(glob.glob('openmeteo_cache/*.csv'))]); t=pd.read_csv('Curah_Hujan_Indonesia_Harian.csv',parse_dates=['time'],usecols=['time','provinsi','kabupaten_kota','temperature_2m_mean','temperature_2m_max','temperature_2m_min','relative_humidity_2m_mean'])
D=d.merge(t,on=['time','provinsi','kabupaten_kota']); m=pd.read_csv('data/meteostat_java_daily_1981_2025_filled.csv.gz',dtype={'station_id':str},parse_dates=['date']); mt=pd.read_csv('data/station_regency_match.csv',dtype={'station_id':str}); mt=mt[mt.used]
an=lambda x:x-x.rolling(31,center=True,min_periods=10).mean(); i=pd.date_range('2021-01-02','2025-12-31'); o=[]
for _,r in mt.iterrows():
    a=m[m.station_id==r.station_id].set_index('date').reindex(i); b=D[(D.provinsi==r.provinsi)&(D.kabupaten_kota==r.kabupaten_kota)].set_index('time').reindex(i)
    for n,c in dict(pres='pressure_msl_mean',wspd='wind_speed_10m_mean',rhum='relative_humidity_2m_mean',tavg='temperature_2m_mean',tmax='temperature_2m_max',tmin='temperature_2m_min').items():
        for k in range(-2,3): o.append((n,k,an(a[n]).corr(an(b[c]).shift(k))))
x=pd.DataFrame(o,columns=['v','k','r']).groupby(['v','k']).r.mean().unstack().round(4); x.to_csv('paper_outputs/tables/day_alignment.csv'); print(x)

# ---- ERA5 vs stations
import pandas as pd,numpy as np,json
from scipy import stats
d=pd.read_csv('paper_outputs/java_era5_daily_2021_2025_analysis.csv.gz',parse_dates=['date']); 
m=pd.read_csv('data/meteostat_java_daily_1981_2025_filled.csv.gz',dtype={'station_id':str},parse_dates=['date']); m=m[m.date>='2021-01-05']
t=pd.read_csv('data/table2_stations.csv',dtype={'station_id':str}); c=d.groupby('station_id')[['grid_lat','grid_lon']].first(); out=[]
for _,r in t.iterrows():
    q=111.2*np.hypot(c.grid_lat-r['Lat.'],(c.grid_lon-r['Lon.'])*np.cos(np.radians(r['Lat.']))); g=q.idxmin()
    x=m[m.station_id==r.station_id].set_index('date').prcp.rename('m').to_frame().join(d[d.station_id==g].set_index('date').prcp.rename('e')).dropna()
    a,b=x.m>=1,x.e>=1; h=(a&b).sum()
    out.append(dict(station=r.station_id,name=r.Station,cell=g,km=q.min(),n=len(x),rho=stats.spearmanr(x.m,x.e).statistic,wet_station=100*a.mean(),wet_era5=100*b.mean(),POD=h/a.sum(),FAR=(b&~a).sum()/b.sum(),mean_station=x.m.mean(),mean_era5=x.e.mean(),P99_station=x.m[a].quantile(.99),P99_era5=x.e[b].quantile(.99)))
o=pd.DataFrame(out); o.round(3).to_csv('paper_outputs/tables/era5_vs_station.csv',index=False); print(o.round(2).to_string()); print(o.select_dtypes('number').mean().round(2).to_dict())
# isolated grid-point storms
p=d.pivot(index='date',columns='station_id',values='prcp'); e=d[d.prcp>=100]; iso=[]
for _,r in e.iterrows():
    nb=c[(abs(c.grid_lat-r.grid_lat)<=.26)&(abs(c.grid_lon-r.grid_lon)<=.26)].index.drop(r.station_id); iso.append((p.loc[r.date,nb].max(),len(nb),r.prcp))
iso=pd.DataFrame(iso,columns=['nbmax','n','p']); print(len(iso),'events; neighbour max <25% of value:',(iso.nbmax<.25*iso.p).sum(),'<50%:',(iso.nbmax<.5*iso.p).sum(), 'no nb',(iso.n==0).sum())
print('neighbour correlation of cells <30km:',end=' '); C=p.corr('spearman'); L=[C.loc[a,b] for a in c.index for b in c.index if a<b and max(abs(c.grid_lat[a]-c.grid_lat[b]),abs(c.grid_lon[a]-c.grid_lon[b]))<=.25]; print(len(L),np.mean(L))
print(e.groupby('date').size().sort_values(ascending=False).head(6))

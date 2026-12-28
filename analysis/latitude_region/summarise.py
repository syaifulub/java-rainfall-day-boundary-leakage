import os
from latitude_region import *
N=box(-6.75,-5.9,105,115); F=[x+"__s" for x in MET]+ST+CAL
A=np.array([np.load(os.path.join(os.environ.get("LEAK_DIR", "../leak_shap"), "boot_LAG_17H", f"{b:04d}.npy")) for b in range(B)]); D={"all":A}; P={"all":share(F,[])}
chk=share(F,[],0); print("draw 0 identical:",np.abs(chk-A[0]).max())
rows=[]; ds=lambda z,ix:100*(z[...,1,ix].sum(-1)-z[...,0,ix].sum(-1))
for k,l in (("REG",REG),("NORTH",N)): D[k]=np.array([np.load(f"ck_{k}/{b:04d}.npy") for b in range(B)]); P[k]=share(F,l)
np.savez_compressed("latitude_region_draws.npz",**D)
for k,n in (("all",0),("REG",len(REG)),("NORTH",len(N))):
    for g,ix in (("Latitude",[6]),("Location",[6,7,8])):
        v=ds(D[k],ix); x=v-ds(D["all"],ix); q=lambda z:tuple(np.percentile(z,[2.5,97.5]))
        rows.append(dict(excluded=k,n_cells=n,predictor=g,Q50=100*P[k][0,ix].sum(),Q99=100*P[k][1,ix].sum(),shift=ds(P[k],ix),lo=q(v)[0],hi=q(v)[1],diff=ds(P[k],ix)-ds(P["all"],ix),dlo=q(x)[0],dhi=q(x)[1]))
T=pd.DataFrame(rows); T.to_csv("latitude_region.csv",index=False); print(T.round(2).to_string())

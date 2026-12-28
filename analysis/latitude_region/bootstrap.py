import sys; from latitude_region import *
F=[x+"__s" for x in MET]+ST+CAL
for nm,l in (("REG",REG),("NORTH",box(-6.75,-5.9,105,115))):
    ck=Path("ck_"+nm); ck.mkdir(exist_ok=True)
    def f(b):
        q=ck/f"{b:04d}.npy"
        if not q.exists(): np.save(q,share(F,l,b))
    Parallel(n_jobs=2,prefer="threads")(delayed(f)(b) for b in range(B)); print(nm,"done",flush=True)

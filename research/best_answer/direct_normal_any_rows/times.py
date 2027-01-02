import warnings, time, numpy as np, surpyval as sp
warnings.simplefilter("ignore")
z=np.random.default_rng(1).normal(size=200); x=50+8*z; lx=np.exp(3+.4*z)
def t(f,k=5):
    b=9
    for _ in range(k):
        s=time.perf_counter(); m=f(); b=min(b,time.perf_counter()-s)
    return m,1e3*b
def go(name,f):
    try:
        m,ms=t(f); print(f"{name:34s} {ms:8.1f} ms {m.optimizer} {m.maximum} {m.maximum_exists} {np.round(m.params,4)} gamma={getattr(m,'gamma',None)}")
    except Exception as e: print(name,type(e).__name__,str(e)[:200])
k=x>42
go("Normal late entry one age",lambda: sp.Normal.fit(x[k],tl=42))
c=(x>55).astype(int); y=np.minimum(x,55)
go("Normal late entry + running",lambda: sp.Normal.fit(y[k],c=c[k],tl=42))
go("Normal window",lambda: sp.Normal.fit(x[(x>42)&(x<60)],tl=42,tr=60))
go("LogNormal offset",lambda: sp.LogNormal.fit(lx+10,offset=True))
go("LogNormal offset + running",lambda: sp.LogNormal.fit(np.minimum(lx,25)+10,c=(lx>25).astype(int),offset=True))
go("LogNormal offset MPS",lambda: sp.LogNormal.fit(lx+10,offset=True,how="MPS"))
go("Normal offset",lambda: sp.Normal.fit(x,offset=True))

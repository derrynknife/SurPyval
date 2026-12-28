import sys,json,numpy as np,time,warnings,surpyval as sp; warnings.simplefilter("ignore")
print(sp.__file__)
try:
    from surpyval.univariate.parametric.fitters import direct_windows as D, direct_shape as S
    log=[]; b0=S.best_in_windows; l0=D._lower_end; k0=D._look; looks=[0]
    def b(*a):
        t=time.perf_counter(); looks[0]=0; r=b0(*a); log.append((r is not None,round(1e3*(time.perf_counter()-t),1),looks[0])); return r
    def l(*a): r=l0(*a); log.append(("lower",None if r is None else r.tolist())); return r
    def kk(*a): looks[0]+=1; return k0(*a)
    S.best_in_windows=b; D._lower_end=l; D._look=kk
except ImportError: log=[]
def go(lab,x,F=sp.Normal,rep=1,**kw):
    log.clear(); ts=[]
    for _ in range(rep):
        t=time.perf_counter()
        try: m=F.fit(x,**kw); r=(m.optimizer,m.maximum,[float("%.6g"%p) for p in m.params])
        except Exception as e: r=type(e).__name__,str(e)[:70]
        ts.append(time.perf_counter()-t)
    print(f"{lab:34s} {1e3*min(ts):9.1f} ms",*r,log[:3])
r=np.random.default_rng(1)
go("even 5 no best",np.array([.01,.02,.5,.98,.99]),rep=3,tl=0,tr=1)
for m in (30,1000,10000,100000):
    x=5+2*r.normal(size=m)
    go(f"own windows {m}",x,tl=x-r.exponential(2,m),tr=x+r.exponential(3,m))
    go(f"late {m}",x,tl=np.where(r.random(m)<.5,x-r.exponential(2,m),-np.inf))
    x=x[(x>3)&(x<8)]; go(f"one window {m}",x,tl=3,tr=8); go(f"one window LogN {m}",x,F=sp.LogNormal,tl=3,tr=8)
    x=r.random(m); go(f"even {m}",x,tl=0,tr=1)
    x=r.beta(.8,.8,m); go(f"no best, one window {m}",x,tl=0,tr=1)
    if m<=10000: go(f"no best, own windows {m}",x,tl=-1e-3*r.random(m),tr=1+1e-3*r.random(m))

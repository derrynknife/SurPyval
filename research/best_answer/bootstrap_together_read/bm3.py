import copy,time,cProfile,pstats,tracemalloc,numpy as np,surpyval as sp,surpyval._bootstrap as SB
from surpyval.univariate.parametric import _bootstrap as B; real=B._solved_together
for tied in(0,1):
  for late in(0,1):
    for n in(300,3000,10000,30000,100000,300000):
        r=np.random.default_rng([141,n]); x=10*r.weibull(1.5,n); x=np.round(x,2)+.01 if tied else x; kw=dict(c=(x>15).astype(int)); kw.update(tl=x*r.random(n)*(r.random(n)<.5)) if late else 0; m=sp.Weibull.fit(x,**kw); w=[]
        for h in(real,lambda *a:None):
            best=9e9
            for _ in range(2 if n<1e5 else 1):
                B._solved_together=h; mm=copy.deepcopy(m); t=time.perf_counter(); mm.bootstrap(60,random_state=1); best=min(best,time.perf_counter()-t)
            w.append(best)
        print("ties" if tied else "    ","late" if late else "    ","n %7d rows %7d: together %.3f one by one %.3f"%(n,len(B._rows(m)["n"]),*w),flush=True)
r=np.random.default_rng(3); x=10*r.weibull(1.5,100000); m=sp.Weibull.fit(x,c=(x>15).astype(int)); B._solved_together=real
p=cProfile.Profile(); p.enable(); m.bootstrap(60,random_state=1); p.disable(); pstats.Stats(p).sort_stats("tottime").print_stats(9)
for h in(real,lambda *a:None):
    B._solved_together=h; mm=copy.deepcopy(m); mm.__dict__.pop("_bootstrap_refits",None); tracemalloc.start(); mm.bootstrap(60,random_state=1); print("held, peak MB",[v/1e6 for v in tracemalloc.get_traced_memory()]); tracemalloc.stop()

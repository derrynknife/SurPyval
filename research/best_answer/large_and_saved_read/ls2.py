# maximum_check on truncated samples of growing size, on both; time and answer. seeds first
import sys,time,warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
for nm in sys.argv[2].split(","):
    for n in map(int,sys.argv[1].split(",")):
        r=np.random.default_rng([107,n]); x=r.gamma(2.5,1,n)*3
        if nm=="Beta": x=x/(x+8)
        tl=x*r.uniform(0,.8,n); m=getattr(sp,nm).fit(x,tl=tl); t=time.time()
        try: q=m.maximum_check(); a=q.status,q.why[:70]
        except Exception as e: a=repr(e)[:90]
        print(nm,n,a,"%.0fs"%(time.time()-t),flush=True)

"""Uniform.fit: the time, and samples of 60 and 200 beside my search"""
import sys,time,warnings; sys.path.insert(0,'ua'); import numpy as np,surpyval as sp; from lib import *; warnings.simplefilter("ignore")
def make(r,m,kind):
    x=r.uniform(2,10,m); c=np.zeros(m,int); t=np.full(m,-INF); T=np.full(m,INF); lo,hi=x.copy(),x.copy(); u=r.uniform(size=m)
    if "r" in kind: q=u<.3; lo[q]=x[q]*r.uniform(.3,1,q.sum()); hi[q]=INF
    if "l" in kind: q=u>.85; lo[q]=-INF; hi[q]=x[q]*r.uniform(1,1.5,q.sum())
    if "i" in kind: q=(u>.4)&(u<.6); lo[q]*=.9; hi[q]*=1.1
    if "L" in kind: q=r.uniform(size=m)<.5; t[q]=np.where(np.isfinite(lo),lo,hi)[q]*r.uniform(.2,.95,q.sum()); 
    if "T" in kind: q=(r.uniform(size=m)<.3)&np.isfinite(hi); T[q]=hi[q]*r.uniform(1.02,1.6,q.sum())
    return dict(xl=lo,xr=hi,tl=t,tr=T)
if __name__=="__main__":
    for m in (60,2000,20000,100000):
        for kind in ("r","rl","ril","rL","rliL","rilLT","rT"):
            r=np.random.default_rng([5,m,len(kind)]); kw=make(r,m,kind); s=time.time()
            try: M=sp.Uniform.fit(**kw); out=(M.params.round(6).tolist(),M.maximum,M.maximum_gap)
            except Exception as e: out=str(e)[:170]
            print(m,kind,"%.1f s"%(time.time()-s),out,flush=True)

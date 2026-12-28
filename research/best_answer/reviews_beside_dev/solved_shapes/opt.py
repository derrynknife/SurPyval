"""solve=True: every answer listed, for the sets of shp.py and for rows made to have two peaks: opt.py OUT FROM TO"""
import sys,json,time,warnings; sys.path.insert(0,"mp"); warnings.simplefilter("ignore")
from shp import *
out=open(sys.argv[1],"w")
def two(i):   # two clusters in groups, counts 1..1e5
    r=np.random.default_rng([281228,95,i]); m=int(r.integers(5,14)); lo=np.sort(np.exp(r.normal(0,1.5,m)))*10; hi=lo*np.exp(r.uniform(.02,.9,m)); q=r.uniform(size=m); hi=np.where(q<.2,INF,hi); lo=np.where(q>.85,0.,lo); return ("ExpoWeibull","GeneralizedGamma")[i%2],lo,hi,r.integers(1,30,m)*int(10**r.integers(0,5))
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    for w in (0,1):
        if w: nm,lo,hi,n=two(i)
        else:
            nm,lo,hi,n,wt,_=case(i)
            if wt: continue
        t=time.time()
        try:
            M=getattr(sp,nm).fit(xl=lo,xr=hi,n=n,solve=True); s=getattr(M,"solution",None)
            d=dict(p=M.params.tolist(),mx=M.maximum,gap=M.maximum_gap,o=[(q.params.tolist(),q.below_best) for q in s.optima] if s else None)
        except Exception as e: d=dict(err=type(e).__name__+str(e)[:80])
        print(json.dumps(dict(k=[w,i],nm=nm,t=round(time.time()-t,2),**d)),file=out,flush=True)

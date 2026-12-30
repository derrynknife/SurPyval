"""Data sets with a known number of peaks (count_optima, proven)."""
import sys,warnings,time,pickle; sys.path.insert(0,"/tmp/claude-0/s/079033832122/scratchpad/eq")
import numpy as np, surpyval as sp
from multiprocessing import Pool
from collections import Counter
inf=np.inf
def groups(r):
    """a few groups, each looked at once, some late, some cut off"""
    x,c,n,tl,tr=[],[],[],[],[]
    for g in range(int(r.integers(2,6))):
        l=0. if r.random()<.45 else float(np.exp(r.uniform(-1,2.5))); at=l+float(np.exp(r.uniform(-1.5,3))); e=inf if (g==0 or r.random()<.6) else at+float(np.exp(r.uniform(-1,3)))
        N=int(r.integers(5,200)); k=int(np.clip(r.binomial(N,r.beta(.6,.6)),1,N-1))
        x+=[at,at]; c+=[-1,1]; n+=[k,N-k]; tl+=[l,l]; tr+=[e,e]
    return dict(x=x,c=c,n=n,tl=tl,tr=tr)
def mixed(r):
    d=groups(r)
    for _ in range(int(r.integers(1,12))):
        l=0. if r.random()<.5 else float(np.exp(r.uniform(-1,2.5))); at=l+float(np.exp(r.uniform(-1.5,3))); e=inf if r.random()<.5 else at+float(np.exp(r.uniform(-1,3)))
        d["x"].append(at); d["c"].append(0); d["n"].append(int(r.integers(1,20))); d["tl"].append(l); d["tr"].append(e)
    return d
def job(seed):
    r=np.random.default_rng(7000+seed); d=(groups if seed%3 else mixed)(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            t=time.perf_counter(); m=sp.Weibull.fit(**d); t1=time.perf_counter(); q=m.solution.count_optima(); t2=time.perf_counter()
            return seed,d,m.maximum,(q.how,q.number),[tuple(m.params)]+[tuple(p.params) for p in m.other_peaks],t1-t,t2-t1
        except Exception as e: return seed,d,type(e).__name__,(str(e)[:80],None),[],0,0
if __name__=="__main__":
    a,b=int(sys.argv[1]),int(sys.argv[2])
    with Pool(4) as P: R=P.map(job,range(a,b),chunksize=4)
    pickle.dump(R,open(f"sets_{a}.pkl","wb")); print(Counter((x[2],x[3][0][:40],x[3][1]) for x in R)); print("median count time",np.median([x[6] for x in R if x[3][0]=="exactly"]))

"""Failures with no cause recorded: does at_a_limit take a real peak for a limit?"""
import warnings,sys,collections
import numpy as np, surpyval as sp
from surpyval.univariate.competing_risks import _alone
from surpyval.univariate.competing_risks.parametric import parametric_competing_risks as P
warnings.simplefilter("ignore"); np.seterr(all="ignore")
log=[]
real=P.at_a_limit
def spy(x,c,n,e,*z):
    r=real(x,c,n,e,*z); log.append((r,z[-1],None if e is None else any(u is None for u in e))); return r
P.at_a_limit=spy
C=collections.Counter()
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng(31000+s); k=int(r.integers(2,5)); W=[]; E=[]; N=[]
    for w in range(k):
        for q in ("a","b",None):
            if q=="b" and w>0 and r.random()<.7: continue
            m=int(r.integers(0,8))
            if m: W.append([w,w+1.]);E.append(q);N.append(m)
    E=np.array(E,object); 
    if not {"a","b"}<=set(E): continue
    log.clear()
    try: m=sp.ParametricCompetingRisks.fit(np.array(W),E,c=np.full(len(E),2),n=np.array(N),dist=sp.Weibull); o=m.maximum
    except Exception as x: o=type(x).__name__+" "+str(x)[:60]
    lim=log[-1][0] if log else None
    C[o[:40],lim]+=1
    if lim:
        P.at_a_limit=lambda *a:False
        try: m=sp.ParametricCompetingRisks.fit(np.array(W),E,c=np.full(len(E),2),n=np.array(N),dist=sp.Weibull); print(s,"LIMIT",m.maximum,m.neg_ll(),[v.params.round(3).tolist() for v in m.models.values()] if hasattr(m,"models") else "",list(zip(np.array(W)[:,0],E,N)),flush=True)
        except Exception as x: print(s,"LIMIT",repr(x)[:80])
        P.at_a_limit=spy
print(C)

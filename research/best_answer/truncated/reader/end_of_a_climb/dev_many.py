"""dev_fit.py on random data with counts of 1: is a fit below the flat limit
called verified, or given without a warning?  python dev_many.py FIRST LAST"""
import sys,warnings,numpy as np,surpyval as sp
from surpyval.univariate.regression import _no_maximum as nm
r0=nm.windowed_proof; seen=[]
def spy(m,rows):
    p=r0(m,rows); seen.append(p); return p
nm.windowed_proof=spy; low=silent=fits=0; from collections import Counter; C=Counter()
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([seed,81]); G=int(r.integers(2,4)); x=[];c=[];tl=[];Z=[]
    for g in range(G):
        near=g>0 and r.random()<.7; m=int(r.integers(1,3)) if near else int(r.integers(3,12))
        a=np.round(r.uniform(2,10,m),1); t=a-10.**-r.integers(3,7,m) if near else np.round(1+(a-1)*r.random(m)*.5,2)
        d=np.zeros(m,int) if near else (r.random(m)<.6).astype(int); d[0]=0
        x+=[*a];c+=[*d];tl+=[*t];Z+=[g]*m
    x,c,tl,Z=map(np.array,(x,c,tl,Z)); y,t=np.log(x),np.log(tl)
    if np.any(y<=t): continue
    lim=0
    for g in range(G):
        i=Z==g; D=(c[i]==0).sum(); lim+=D*np.log(D/(y-t)[i].sum())-D-y[i][c[i]==0].sum()
    seen.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.LogNormalAFT.fit(x=x,c=c,tl=tl,Z=np.eye(G)[Z][:,1:]); ll=-m.neg_ll()
        except Exception as e: ll=None; C[type(e).__name__]+=1
    p=seen[0] if seen else None; short=p is not None and p.to_beat is not None and -p.to_beat<lim-1e-6; low+=short
    if ll is None: continue
    fits+=1; words=" ".join(str(v.message) for v in w); told=any(q in words for q in("No finite max","did not reach","unverified","not verified"))
    if ll<lim-1e-6: C["below, "+("told" if told else "SILENT")]+=1
    if ll<lim-1e-6 and not told: print("SILENT seed",seed,"limit %.6f fit %.6f"%(lim,ll),"to beat",p and p.to_beat and -p.to_beat,"exists",p and p.exists,getattr(m,"maximum",None),[str(v.message)[:90] for v in w])
print("fits",fits,"number to beat too low",low,dict(C))

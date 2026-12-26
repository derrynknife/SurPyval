"""best_exists against the conditions as Theorems 7, 8, 11, 12's count and 15 state them, on every small case, in exact arithmetic where the mean of logs allows."""
import itertools,numpy as np,surpyval as sp
from collections import Counter
from surpyval.univariate.parametric.fitters import spacings_proof as s, squares_proof as q
np.seterr(all="ignore"); C=Counter(); bad=[]
S7=[sp.Weibull,sp.LogNormal,sp.LogLogistic,sp.Normal,sp.Logistic,sp.Gumbel,sp.GumbelLEV]
units=[(x,c) for x in(1.,2.,3.) for c in(-1,0,1)]
for N in(1,2,3,4):
    for u in itertools.combinations_with_replacement(units,N):
        x=np.array([a for a,_ in u]); c=np.array([b for _,b in u]); f=x[c==0]
        if not f.size: continue
        r=s.spacings_of(x,c,np.ones(N)); A=np.unique(f)
        for d in S7:
            y=np.log(x) if d in S7[:3] else x; a=A[0]; far=((c==-1)&(x<a)).any() or ((c==1)&(x>a)).any()
            if A.size>1: t=True
            elif f.size>1: t=bool(far)
            else:
                U,V=y[(c==0)|(c==-1)].mean(),y[(c==0)|(c==1)].mean(); t="line" if np.all(x==a) else bool(far and U>V+1e-12)
                if t is False and far and abs(U-V)<1e-12: t=False
            g,why=s.best_exists(d,r); g="line" if g and why else g; C["spacings",str(t)]+=1
            if g!=t: bad.append(("Th 7",d.name,u,t,g))
        for d in(sp.Exponential,sp.Rayleigh):
            if s.best_exists(d,r)[0] is not True: bad.append(("Th 8",d.name,u,s.best_exists(d,r)))
            if (s.best_exists(d,r,True)[0] is True)!=(A.size>1): bad.append(("Th 10",d.name,u))
        for d in S7[:3]:
            t11=(f==A[0]).sum()>1 and not ((c==-1)&(x<A[0])).any()
            if (s.best_exists(d,r,True)[0] is False)!=t11: bad.append(("Th 11",d.name,u))
P=[0,.2,.5,.8]
for k in(2,3,4):
    for p in itertools.combinations_with_replacement(P,k):
        p=np.array(p); x=np.arange(1.,k+1)
        for d in S7+[sp.Gamma]:
            g=q.best_exists(d,x,p)[0]
            if p[-1]==0: t=None
            elif p[0]==p[-1]: t=False
            elif p[0]>0: t=True
            elif p[-2]==0: t=False
            else: t=True if d is sp.GumbelLEV else None
            C["squares",str(t)]+=1
            if g is not t: bad.append(("Th 15",d.name,p.tolist(),t,g))
print(dict(C),"differ",len(bad)); [print(b) for b in bad[:8]]

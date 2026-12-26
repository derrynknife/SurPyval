"""One interval whose likelihood is concave holds the coefficient; the other has an excess at another coefficient alone."""
import sys,warnings;import numpy as np;from collections import Counter
sys.argv=[sys.argv[0],"0","0","any"]+sys.argv[1:]
exec(open("eh.py").read().split("r=np.random.default_rng(seed)")[0])
from surpyval.univariate.relative import _excess_proof as ep, excess_hazard as eh
seed,N=int(sys.argv[4]),int(sys.argv[5]);r=np.random.default_rng(seed);C=Counter();RT=[0.,.01,.03,.1,.2,.3,.5,1.];shown=0
seen=[];o=ep.no_excess
def ne(p): g=o(p);seen.append(g);return g
ep.no_excess=ne
for i in range(N):
    e0,e1=r.integers(1,8,2);d0,d1=r.integers(1,8,2)
    # first interval (0,1]: population rate 0. second (1,9]: rates per unit
    x=[.5,.5];z=[0.,1.];n=[e0,e1];a=[0,0];c=[0,0]
    for g in(0,1):
        for _ in range(int(r.integers(1,4))):
            x.append(float(np.round(r.uniform(1.1,9),1)));z.append(float(g));n.append(int(r.integers(1,8)));cc=int(r.random()<(.7 if g==0 else .3));c.append(cc);a.append(int(r.integers(1,8)))
    x,z,n,a,c=map(np.array,(x,z,n,a,c));k=np.repeat(np.arange(len(x)),n)
    if not ((c==0)&(x>1)).any(): continue
    seen.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:m=sp.ExcessHazard.fit(x,z,c=c,n=n,rate_table=sp.RateTable(RT,ages=np.arange(8)*10),age=a*10.,breaks=[1.])
        except Exception as e:C[type(e).__name__]+=1;continue
    un=bool(np.any((m.rates==0)&~seen[0]));C[m.maximum,"0 by the search" if un else ""]+=1
    X,Zz,A=x[k],z[k][:,None],a[k];p=np.array(RT)[A];ev=c[k]==0
    B=np.linspace(-15,15,401)[:,None];P=prof(B,Zz,X,ev,p,np.array([1.]));best=P.max();s=best+m._neg_ll
    if m.maximum=="verified" and s>m.maximum_gap+1e-7:
        C["FALSE"]+=1
        if shown<2: shown+=1;print("FALSE VERIFIED",seed,i,"short",s,"gap",m.maximum_gap,m.params,"best at",B[P.argmax(),0],"limits",P[0]-best,P[-1]-best,dict(x=x.tolist(),z=z.tolist(),n=n.tolist(),c=c.tolist(),age=(a*10).tolist()),m.maximum_exists,m.maximum_check().status)
print(dict(C))

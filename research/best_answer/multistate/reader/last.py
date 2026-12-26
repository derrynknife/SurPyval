"""Every unit found failed, every cause known: cause b in the last window alone, a in all of them."""
import sys,warnings
import numpy as np, surpyval as sp
np.seterr(all="ignore")
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng(34000+s); k=int(r.integers(3,6)); wd=np.cumsum(np.r_[0,r.integers(1,4,k)]).astype(float)
    W=[];E=[];N=[]
    for w in range(k):
        W.append([wd[w],wd[w+1]]);E.append("a");N.append(int(r.integers(1,9)))
    W.append([wd[k-1],wd[k]]);E.append("b");N.append(int(r.integers(1,9)))
    for d in (sp.Weibull,sp.LogNormal):
        with warnings.catch_warnings(record=True) as w_:
            warnings.simplefilter("always")
            try:
                m=sp.ParametricCompetingRisks.fit(np.array(W),np.array(E,object),c=np.full(len(E),2),n=np.array(N),dist=d)
                o=(m.maximum,round(float(m.neg_ll()),6),[v.params.round(4).tolist() for v in m.models.values()],[str(u.message)[:50] for u in w_])
            except Exception as x: o=(type(x).__name__,str(x)[:110])
        print(s,d.name,o,flush=True)

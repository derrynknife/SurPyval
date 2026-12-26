"""Most failures with no cause recorded, the two causes named in one window alone."""
import warnings,sys
import numpy as np, surpyval as sp
from surpyval.univariate.competing_risks.parametric import parametric_competing_risks as P
warnings.simplefilter("ignore"); np.seterr(all="ignore")
real=getattr(P,"at_a_limit",None); hit=[]
def fit(W,E,N,d):
    try: m=sp.ParametricCompetingRisks.fit(np.array(W,float),np.array(E,object),c=np.full(len(E),2),n=np.array(N),dist=d); return m.maximum,round(float(m.neg_ll()),5),[v.params.round(3).tolist() for v in m.models.values()]
    except Exception as x: return type(x).__name__,str(x)[:90]
for s in range(12):
    r=np.random.default_rng(32000+s); W=[];E=[];N=[]; T=5*r.weibull(2.,60); w=np.floor(T).astype(int)
    for j in np.unique(w):
        k=int((w==j).sum()); q=2 if j==4 and k>4 else 0
        for lab,m in (("a",q),("b",q//2),(None,k-q-q//2)):
            if m: W.append([j,j+1]);E.append(lab);N.append(m)
    for d in (sp.Weibull,sp.LogNormal):
        print(s,d.name,fit(W,E,N,d),end=" ")
        if real:
            P.at_a_limit=lambda *a:False; print("LIFTED",fit(W,E,N,d),end=""); P.at_a_limit=real
        print(flush=True)

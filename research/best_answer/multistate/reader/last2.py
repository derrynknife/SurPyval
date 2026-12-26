"""As last.py, for the other fitters: covariates, three causes, moves between two times, and a window without an end."""
import sys,warnings
import numpy as np, surpyval as sp
np.seterr(all="ignore")
from surpyval.utils.maximum_check import existence
def say(name,s,f):
    with warnings.catch_warnings(record=True) as w_:
        warnings.simplefilter("always")
        try:
            m=f(); g=getattr(m,"params",None)
            p=[np.round(np.ravel(v.params),4).tolist() for v in m.models.values()]
            try: ex=existence(m); ex=(ex.exists,ex.theorem[-10:])
            except Exception as q: ex="FAILS "+repr(q)[:60]
            o=(m.maximum,round(float(m.neg_ll()),5),p,ex,[str(u.message)[:40] for u in w_ if "fewer than" not in str(u.message)])
        except Exception as x: o=(type(x).__name__,str(x)[:90])
    print(s,name,o,flush=True)
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng(35000+s); k=int(r.integers(3,6)); wd=np.cumsum(np.r_[0,r.integers(1,4,k)]).astype(float)
    W=[];E=[]
    for w in range(k):
        for _ in range(int(r.integers(1,7))): W.append([wd[w],wd[w+1]]);E.append("a")
        if r.random()<.5: W.append([wd[w],wd[w+1]]);E.append("c")
    for _ in range(int(r.integers(1,7))): W.append([wd[k-1],wd[k]]);E.append("b")
    W=np.array(W);E=np.array(E,object);two=E!="c"; Z=r.integers(0,2,(len(E),1)).astype(float)
    say("three causes",s,lambda:sp.ParametricCompetingRisks.fit(W,E,c=np.full(len(E),2),dist=sp.Weibull))
    say("two causes",s,lambda:sp.ParametricCompetingRisks.fit(W[two],E[two],c=np.full(two.sum(),2),dist=sp.Weibull))
    say("WeibullPH",s,lambda:sp.ParametricCompetingRisksRegression.fit(W[two],Z[two],E[two],c=np.full(two.sum(),2),model=sp.WeibullPH))
    st=np.full(two.sum(),"w",object)
    say("moves forward",s,lambda:sp.ParametricMultiState.fit(np.full(two.sum(),np.nan),E[two],st,xl=W[two][:,0],xr=W[two][:,1],dist=sp.Weibull,clock="forward"))
say("no end, all of it",0,lambda:sp.ParametricCompetingRisks.fit([[0,np.inf]]*5,["a","a","b","b","b"],c=[2]*5,dist=sp.Weibull))
say("no end, some",0,lambda:sp.ParametricCompetingRisks.fit([[0,2],[2,np.inf],[2,np.inf],[0,2]],["a","a","b","a"],c=[2]*4,n=[4,3,3,1],dist=sp.Weibull))

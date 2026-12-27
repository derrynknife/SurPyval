"""WeibullPH and WeibullAFT whole: every kind of row x window x weights/centre/start, hard data among them; one line each. wm.py OUT FIRST LAST"""
from sol import sample
import numpy as np,surpyval as sp,warnings,json,sys,time
out=open(sys.argv[1],"w"); INF=np.inf
def fl(v): return [None if not np.isfinite(q) else float(q) for q in np.ravel(np.asarray(v,float))]
for s in range(int(sys.argv[2]),int(sys.argv[3])):
    X,Z,c,N,kind=sample(s); r=np.random.default_rng([9801,s]); n=len(c); u=r.integers(0,3,n)
    if s%7==0 and n>5: Z[:,0]=(np.arange(n)<n//3); c[(Z[:,0]>0)]=1; X[Z[:,0]>0,1]=X[Z[:,0]>0,0]   # a group that never fails
    if s%11==0 and Z.shape[1]>1: Z[:,1]=2*Z[:,0]+1
    if s%13==0: Z[:,0]=1.
    lo=X.min(1); hi=X.max(1)
    OPT={"":{},"n":dict(n=N),"w":dict(w=np.round(r.uniform(.2,3,n),2)),"center":dict(center=True),"init":dict(init=np.r_[hi.max(),1.,np.zeros(Z.shape[1])])}
    if s%4==0: OPT.update({"tl":dict(tl=.2*lo),"tr":dict(tr=np.where(c==1,INF,3*hi)),"fixed":dict(fixed={"beta":2.}),"penalizer":dict(penalizer=.1)})
    if s%4==1: OPT["init"]=dict(init=np.r_[1.,1.,np.full(Z.shape[1],5.)])
    for on,kw in OPT.items():
        for F in (sp.WeibullPH,sp.WeibullAFT):
            t=time.time()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    m=F.fit(X,Z,c=c,**kw); t=time.time()-t; o=[float(-m.neg_ll()),str(m.maximum),fl(m.params),None]
                    try: o[3]=fl(m.standard_errors())
                    except Exception as e: o[3]=type(e).__name__
                    o.append(m.maximum_gap)
                except Exception as e: t=time.time()-t; o=[None,type(e).__name__,str(e)[:260],None,None]
            out.write(json.dumps([[s,"/".join(map(str,kind)),on,F.fit.__self__.name if hasattr(F,"name") else str(F is sp.WeibullPH)],*o,[str(q.message)[:200] for q in w],round(t,3)])+"\n"); out.flush()

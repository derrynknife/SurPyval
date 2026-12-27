# seed 71290 (+k): my own programme for Theorem 5 against the fits
import warnings,collections,sys; import numpy as np, surpyval as sp
from scipy.optimize import linprog
rng=np.random.default_rng(int(sys.argv[1])); C=collections.Counter()
for k in range(int(sys.argv[2])):
    ns,no,p=int(rng.integers(3,9)),int(rng.integers(1,7)),int(rng.integers(1,4)); m=ns+no
    sub=np.arange(m)<ns; c=np.where(sub,(rng.random(m)<.5).astype(int),0); x=rng.integers(1,int(rng.integers(5,14)),m).astype(float); x[0]=x.max()+1; c[0]=1
    Z=rng.integers(0,int(rng.integers(2,5)),(m,p)).astype(float); 
    if k%4==0: Z=Z/10
    tl=np.where(rng.random(m)<.2,np.floor(x*rng.random(m)),0.)
    st=None; N=40; w=np.ones(m)
    me="self-prentice"
    if k%3==0 and ns>=5:
        me="borgan-i"; st=np.array([0,1]*m)[:m]; N={0:30,1:45}
    case=np.flatnonzero(c==0); Q=[np.flatnonzero(sub&(tl<x[i])&(x>=x[i])) for i in case]
    if any(len(q)==0 for q in Q): continue
    if not any(np.ptp(Z[np.r_[q]],axis=0).any() for q in Q): lvl=True
    nq=len(case); s=sum(Z[i]-Z[q].mean(0) for i,q in zip(case,Q)); A=[np.r_[-Z[case].sum(0),np.ones(nq)]]
    for j,q in enumerate(Q):
        for r in q: e=np.zeros(nq); e[j]=-1; A.append(np.r_[Z[r],e])
    r=linprog(np.r_[-s,np.zeros(nq)],A_ub=np.array(A),b_ub=np.zeros(len(A)),bounds=[(-1,1)]*p+[(None,None)]*nq); run=-r.fun>1e-7
    out={}
    for meth in(me,"prentice"):
        if meth=="prentice" and st is not None: continue
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: f=sp.CoxPH.fit_case_cohort(x,Z,sub,N,c=c,tl=tl,method=meth,sampling_strata=st); out[meth]=f.maximum; se=np.asarray(f.standard_errors() if callable(getattr(f,"standard_errors",None)) else np.sqrt(np.diag(f.covariance()) if hasattr(f,"covariance") else [0]),float)
            except Exception as e: out[meth]=type(e).__name__; msg=str(e)
    C[me,"runs off" if run else "best",out[me]]+=1
    if run!=(out[me]=="NoFiniteMaximumError"): print("!!",sys.argv[1],k,me,"mine",run,"fit",out[me],p,-r.fun, msg[:160] if "Error" in out[me] or "Refusal" in out[me] else "")
    if "prentice" in out: C["prentice",run,out["prentice"]]+=1
for a in sorted(C.items(),key=str): print(a)

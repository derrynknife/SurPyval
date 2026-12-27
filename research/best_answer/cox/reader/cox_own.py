# seed 61840: my own linear programme for N = L and my own dimension of L, against CoxPH.fit; four ways of ties, weights, strata, late entry
import warnings,collections; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from scipy.optimize import linprog
rng=np.random.default_rng(61840); C=collections.Counter()
def events(x,l,c,s):
    for g in np.unique(s):
        for t in np.unique(x[(c==0)&(s==g)]):
            R=np.flatnonzero((s==g)&(l<t)&(x>=t)); D=np.flatnonzero((s==g)&(x==t)&(c==0)); yield D,np.setdiff1d(R,D)
def conds(Z,ev,breslow):
    G=[];E=[]                       # G d >= 0, E d = 0; level space: rows both
    for D,S in ev:
        if breslow:
            for j in D[1:]: E.append(Z[j]-Z[D[0]])
            for k in S: G.append(Z[D[0]]-Z[k])
        else:
            for j in D:
                for k in S: G.append(Z[j]-Z[k])
    p=Z.shape[1]; G=np.array(G).reshape(-1,p); E=np.array(E).reshape(-1,p)
    levelrows=[]
    for D,S in ev:
        if breslow or len(S):
            R=np.r_[D,S]; levelrows+=[Z[k]-Z[R[0]] for k in R]
    M=np.array(levelrows).reshape(-1,p); rank=np.linalg.matrix_rank(M) if len(M) else 0
    if not len(G): return False,rank
    r=linprog(-G.sum(0),A_ub=-G,b_ub=np.zeros(len(G)),A_eq=E if len(E) else None,b_eq=np.zeros(len(E)) if len(E) else None,bounds=[(-1,1)]*p)
    return bool(-r.fun>1e-7),rank
for k in range(700):
    m=int(rng.integers(4,13)); p=int(rng.integers(1,4)); Z=rng.integers(0,int(rng.integers(2,5)),(m,p)).astype(float)
    x=rng.integers(1,int(rng.integers(4,12)),m).astype(float); c=(rng.random(m)<.4).astype(int); c[0]=0
    l=np.where(rng.random(m)<.4,np.floor(x*rng.random(m)),0.); s=rng.integers(0,2,m) if rng.random()<.3 else np.zeros(m,int)
    w=rng.uniform(.2,5,m).round(2); ev=list(events(x,l,c,s))
    for tie in("breslow","efron","exact","kalbfleisch-prentice"):
        run,rank=conds(Z,ev,tie in("breslow","efron")); kw=dict(w=w) if tie in("breslow","efron") and k%2 and not s.any() else {}
        try: f=sp.CoxPH.fit(x,Z,c=c,tl=l,strata=(s if s.any() else None),tie_method=tie,**kw); said=f.maximum; est=int(np.sum(np.isfinite(f.beta))) if hasattr(f,"beta") else int(np.sum(np.isfinite(f.params)))
        except Exception as e: said=type(e).__name__; est=None; msg=str(e)[:120]
        C[tie,"runs off" if run else "best",said]+=1
        if run!=(said=="NoFiniteMaximumError") or (not run and est!=rank): print("!!",k,tie,"mine",run,rank,"fit",said,est, msg if est is None else "")
for a in sorted(C.items(),key=str): print(a)

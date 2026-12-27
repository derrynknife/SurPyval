"""Competing risks (parametric, causes together or apart, with covariates) and panel multi-state fits: what each tree says."""
import sys,json,warnings,signal,numpy as np,surpyval as sp
def _l(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,_l); np.seterr(all="ignore"); out=open(sys.argv[3],"w")
def rec(s,t,f):
    signal.alarm(60)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f(); o=[str(getattr(m,"maximum","")),str(getattr(m,"maximum_gap","")) !="None"]; 
        except Exception as e: m=None; o=[type(e).__name__,str(e)[:300]]
    signal.alarm(0); v=None
    for a in ("neg_ll","log_likelihood","loglik"):
        try: q=getattr(m,a); v=float(q() if callable(q) else q); break
        except Exception: pass
    out.write(json.dumps([s,t,o,None if v is None else round(v,5),[str(q.message)[:300] for q in w]])+"\n"); out.flush()
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,2600]); n=int(r.choice([5,8,20,50])); x=np.round(r.weibull(1.5,n)*10,1)+.1; e=[None if r.random()<.3 else str(r.choice(["a","b"])) for _ in range(n)]; D=[sp.Weibull,sp.LogNormal,sp.Exponential,sp.Gompertz][s%4]
    c=np.array([1 if v is None else 0 for v in e]); tl=np.round(x*r.uniform(0,.9,n),2) if s%3==0 else None; k={} if tl is None else dict(tl=tl)
    rec(s,"PCR",lambda:sp.ParametricCompetingRisks.fit(x,e=e,c=c,dist=D,**k))
    q=(c==0)&(r.random(n)<.4); X=np.c_[np.where(q,np.floor(x),x),np.where(q,np.ceil(x+.01),x)]; c2=np.where(q,2,c)
    rec(s,"PCR int",lambda:sp.ParametricCompetingRisks.fit(X,e=e,c=c2,dist=D,**({} if tl is None else dict(tl=np.minimum(tl,X[:,0]*.99)))))
    st=[]; t=[]; i=[]
    for j in range(int(r.choice([4,10,25]))):
        z=0; u=0.
        for _ in range(int(r.integers(2,5))):
            i.append(j); t.append(round(u,2)); st.append(z); u+=r.exponential(2)+.1; z=min(2,z+int(r.random()<.45)) if s%2 else (2 if r.random()<.2 else int(r.integers(0,2)) if z!=2 else 2)
            if st[-1]==2: break
    A=[(0,1),(1,2)] if s%2 else [(0,1),(1,0),(0,2),(1,2)]
    rec(s,"panel",lambda:sp.PanelMultiState.fit(t,st,i,transitions=A))
    z1=np.array([[float(j%2)] for j in i]); rec(s,"panel reg",lambda:sp.PanelMultiStateRegression.fit(t,st,i,Z=z1,transitions=A))
    if s%4==0: rec(s,"par panel",lambda:sp.ParametricPanelMultiState.fit(t,st,i,transitions=A))
    Zc=np.round(r.normal(size=(n,1)),2); rec(s,"PCR reg",lambda:sp.ParametricCompetingRisksRegression.fit(x,Z=Zc,e=e,c=c)); rec(s,"PCR reg int",lambda:sp.ParametricCompetingRisksRegression.fit(X,Z=Zc,e=e,c=c2))

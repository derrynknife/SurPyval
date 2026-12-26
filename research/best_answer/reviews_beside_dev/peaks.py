"""Refusals by Theorems 3 and 20 against my own profile in theta (power law, gamma, no covariates): is an ordinary peak ever refused, or a kept one no peak?"""
import sys,time,warnings,collections,numpy as np; warnings.simplefilter("ignore")
from scipy.optimize import minimize_scalar
from surpyval import CrowAMSAA
r=np.random.default_rng([8910,int(sys.argv[1])]); C=collections.Counter(); t0=time.time()
def prof(T,n):
    L=np.log(T/T.max()); N=n.sum(); ev=(n*np.log(T)).sum()
    def pb(th):
        def g(b):
            q=0.
            f=lambda q:N*q-((n+1/th)*np.logaddexp(0,np.log(th)+q+b*L)).sum()
            lo,hi=-60.,60+b*abs(L.min())   # concave: Newton on the slope by bisection
            for _ in range(70):
                m=(lo+hi)/2; y=np.log(th)+m+b*L; s=N-((n*th+1)/th/(1+np.exp(-y))).sum()
                lo,hi=(m,hi) if s>0 else (lo,m)
            return f(lo)+N*(np.log(b)-b*np.log(T.max()))+(b-1)*ev+sum(np.log1p(th*np.arange(int(k))).sum() for k in n)
        a=minimize_scalar(lambda u:-g(np.exp(u)),bounds=(-3,14),method="bounded",options=dict(xatol=1e-9)); return -a.fun
    ts=np.geomspace(1e-3,300,28); p=np.array([pb(t) for t in ts]); d=np.diff(p); s=d>1e-9
    k=[i for i in range(1,len(p)-1) if p[i]>p[i-1]+1e-9 and p[i]>p[i+1]+1e-9]
    return ("0 " if d[0]<0 else "")+("inside" if k else ""),[ts[i] for i in k]
while time.time()-t0<100:
    G=int(r.integers(2,8)); T=np.round(r.uniform(5,60,G),1); n=(r.random(G)<.75).astype(int)
    if r.random()<.4: n[r.integers(G)]=2
    if n.sum()<2 or T[n>0].min()==T.max(): continue
    x=np.r_[tuple(np.full(k+1 if k==0 else k,t) for k,t in zip(n,T))]; i=np.repeat(np.arange(G),np.maximum(n,1)); c=np.concatenate([[1] if k==0 else [0]*k for k in n])
    pk,at=prof(T,n)
    try:
        with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); f=CrowAMSAA.fit(x,i,c,frailty="gamma")
        st="%s at %s%s"%(f.maximum,"0" if f.theta==0 else ">0"," W" if any("peak" in str(w.message) for w in W) else "")
    except Exception as e: st="REFUSED "+type(e).__name__
    C[st+" | peaks: "+(pk or "none")]+=1
    if (st.startswith("REF") and pk) or (not st.startswith("REF") and not pk): print(st,pk,at,T.tolist(),n.tolist())
for k in sorted(C.items()): print(*k)

"""PanelMultiStateRegression, small data, some fast: ends, labels."""
import sys,json,time,warnings,numpy as np,surpyval as sp; out=[]
SH=[[(0,1),(1,0)],[(0,1),(1,2),(2,0),(1,0)],[(0,1),(1,0),(1,2)]]
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([20461299,i]); tr=SH[i%3]; k=max(max(t) for t in tr)+1; Q=np.zeros((k,k)); sc=r.choice([.3,1,8]); X,S,I,Z=[],[],[],[]
    for u,v in tr: Q[u,v]=sc*r.exponential()
    for u in range(int(r.integers(10,40))):
        t=np.cumsum(r.uniform(.5,1.5,int(r.integers(2,6)))); s=int(r.integers(0,k)); now=0.; z=float(r.integers(0,2))
        for v in t:
            while True:
                q=Q[s].sum()*np.exp(.5*z); w=r.exponential(1/q) if q>0 else np.inf
                if now+w>v: now=v; break
                now+=w; s=int(r.choice(k,p=Q[s]/Q[s].sum()))
            X.append(round(float(v),2)); S.append(s); I.append(u); Z.append(z)
    t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.PanelMultiStateRegression.fit(X,np.array(Z)[:,None],S,I,transitions=tr); rec=[m.maximum,float(m.neg_ll()),np.round(np.ravel(m._theta),4).tolist()]
        except Exception as e: rec=[type(e).__name__,None,str(e)[:150]]
    lik=m._likelihood(); keep=(m,lik); out.append([i,i%3,*rec,[str(v.message)[:200] for v in w if "fewer than" not in str(v.message)],time.time()-t0])

from scipy.optimize import minimize
rg=np.random.default_rng(3); b=lik.fun(m._theta); print("fit",b)
E=[]
with np.errstate(all="ignore"), warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for _ in range(80):
        o=minimize(lik.fun,np.r_[rg.normal(0,1.5,2),rg.normal(0,1.5,2)],jac=lik.jac,method="BFGS",options=dict(gtol=1e-9)); E.append((float(o.fun),np.round(o.x,3).tolist()))
E.sort(key=lambda t:t[0]); print(E[:4])

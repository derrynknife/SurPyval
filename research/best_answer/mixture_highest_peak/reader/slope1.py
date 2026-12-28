"""Theorem 1 and 4, the turn alone: rows and shares anyhow, both slope equations exact, and the second derivative along the turn as low as a search can make it.
Theorem 1: shares any in (0,1).  Beyond the limit it must be above 0 at every such point."""
import sys,numpy as np; from scipy.optimize import linprog,minimize
r=np.random.default_rng(int(sys.argv[1])); T=float(sys.argv[2]); import time; t0=time.time(); low={}
# at fixed ages and part the second derivative is sum n r[(1-r)h'^2+h'']: concave in r, two linear equations. The least is at a vertex: at most 2 shares inside (0,1), the others 0 or 1.
while time.time()-t0<T:
    M=int(r.integers(2,7)); n=r.choice([1,1,1,2,5,20,.3],M).astype(float) if r.random()<.6 else np.ones(M)
    p=int(r.integers(M)); zp=r.uniform(-1.35,.8066); nu=max(1,n[p]/np.min(np.delete(n,p)))
    L=(nu+2.7)*(1 if r.random()<.6 else np.exp(r.exponential(.3))); below=r.random()<.3
    if below: L*=r.uniform(.8,1)
    t=np.zeros(M); 
    for j in range(p-1,-1,-1): t[j]=t[j+1]-L*(1 if j==p-1 or r.random()<.3 else 1)*(1 if r.random()<.5 else 1+r.exponential(.5)) if j==p-1 else t[j+1]-r.exponential(2)
    for j in range(p+1,M): t[j]=L*(1 if r.random()<.5 else 1+r.exponential(.5)) if j==p+1 else t[j-1]+r.exponential(1)
    z=zp+t; x=np.exp(np.minimum(z,600)); 
    h1=1+t*(1-x); h2=t*(1-x)-t*t*x; A=np.array([n*(1-x),n*h1])
    # over odds that go to 0 far out: u=r*x may be the finite one: enumerate vertices by hand
    best=None
    from itertools import combinations,product
    for I in combinations(range(M),2):
        rest=[k for k in range(M) if k not in I]
        for v in product((0.,1.),repeat=len(rest)):
            b=-A[:,rest]@np.array(v) if rest else np.zeros(2); B=A[:,I]
            S=np.abs(B).max(0); d=np.linalg.det(B/S)
            if abs(d)<1e-12: continue
            s=np.linalg.solve(B/S,b)/S
            if (s<0).any() or (s>1).any(): continue
            q=np.zeros(M); q[list(I)]=s; q[rest]=v
            if q.sum()==0: continue
            val=np.sum(n*q*((1-q)*h1**2+h2))/np.sum(n*q*(1+np.abs(h1)))
            if best is None or val<best[0]: best=(val,q)
    if best is None: continue
    key=("below" if below else "at or past",M); 
    if key not in low or best[0]<low[key][0]: low[key]=(best[0],L/(nu+2.7),nu,zp,t.round(3).tolist(),n.tolist(),best[1].tolist())
for k in sorted(low): print(k,*low[k])

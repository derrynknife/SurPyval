"""PanelMultiState: ends, labels and warnings on random visits."""
import sys,json,time,warnings,numpy as np,surpyval as sp
from surpyval.utils.no_maximum import fit_anyway
seed,a,b=map(int,sys.argv[2:5]); out=[]
SHAPES=[[(0,1),(1,0)],[(0,1),(1,2),(2,0),(1,0)],[(0,1),(1,0),(1,2)],[(0,1),(1,0),(0,2),(1,2)],[(0,1),(1,2),(2,3),(1,0),(2,1)]]
for i in ([int(v) for v in sys.argv[5].split(",")] if len(sys.argv)>5 else range(a,b)):
    r=np.random.default_rng([seed,i]); tr=SHAPES[[1,0,1][i%3]]; k=max(max(t) for t in tr)+1; Q=np.zeros((k,k)); sc=r.choice([.3,1,5])
    for (u,v) in tr: Q[u,v]=sc*r.exponential()
    X,S,I=[],[],[]
    for u in range(int(r.integers(3,14))):
        t=np.cumsum(r.uniform(.5,1.5,int(r.integers(2,6)))); s=int(r.integers(0,k)) if i%2 else 0; now=0.; 
        for v in t:
            while True:
                q=Q[s].sum(); w=r.exponential(1/q) if q>0 else np.inf
                if now+w>v: now=v; break
                now+=w; s=int(r.choice(k,p=Q[s]/q))
            X.append(round(float(v),2)); S.append(s); I.append(u)
    if i%7==0: S=list(map(int,r.integers(0,k,len(S)))) if len(tr)>1 and not any(not Q[j].any() for j in range(k)) else S
    t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.PanelMultiState.fit(X,S,I,transitions=tr); rec=[m.maximum,float(m.neg_ll()),np.ravel(m.params).tolist()]
        except Exception as e: rec=[type(e).__name__,None,str(e)[:150]]
    print(i,SHAPES[[1,0,1][i%3]],"visits",[[(X[j],S[j]) for j in range(len(X)) if I[j]==u] for u in sorted(set(I))]) if len(sys.argv)>6 else None
    out.append([i,[1,0,1][i%3],*rec,[str(v.message)[:230] for v in w if "fewer than" not in str(v.message)],time.time()-t0])
json.dump(out,open(sys.argv[1],"w"))

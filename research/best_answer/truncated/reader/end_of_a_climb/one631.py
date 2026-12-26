import re,numpy as np,mpmath as mp
import surpyval.utils.windowed_maximum_proof as W
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); INF=np.inf; seed=631
src=open("../wt/kkt2.py").read(); a=src.index("    rng="); b=src.index("    if a is None"); exec("\n".join(l[4:] for l in src[a:b].splitlines()).replace("continue","pass"))
v,at=a; k=at.k; eta=X@k; w=s-l; print("value",v,"firm",at.firm); print("eta",eta); print("f",f,"g",g,"n",n)
import scipy.optimize as so
# sets of running units above 0 / held at 0, each solved exactly by Newton in 50 digits; feasible ones are laws of the flat limit
mp.mp.dps=50; import itertools; R=np.flatnonzero(~f); best=None
F=lambda k:float(n[f]@np.log((X@k)[f])-(n*w)@np.maximum(X@k,0)) if np.all((X@k)[f]>0) else -INF
print("F(k)",F(k)); p=X.shape[1]
for st in itertools.product("+0-",repeat=len(R)):
    if len(R)>7: break
    held=R[[c=="0" for c in st]]; on=R[[c=="+" for c in st]]
    V=np.eye(p)
    if len(held): _,sv,Vt=np.linalg.svd(X[held]); V=Vt[int((sv>1e-12).sum()):].T
    if V.shape[1]==0: continue
    Y=mp.matrix((X@V).tolist()); q=V.shape[1]; h=mp.matrix((V.T@k).tolist()); 
    if min((X@(V@np.array(h.tolist(),float).ravel()))[f])<=0: continue
    ok=True
    val=lambda h:sum(M*(mp.log(e) if e>0 else -mp.inf) for M,e in ((int(n[i]),sum(Y[i,j]*h[j] for j in range(q))) for i in np.flatnonzero(f)))-sum(int(n[i])*mp.mpf(float(w[i]))*sum(Y[i,j]*h[j] for j in range(q)) for i in [*np.flatnonzero(f),*on])
    cur=val(h)
    for _ in range(80):
        gr=mp.zeros(q,1);H=mp.zeros(q,q)
        for i in [*np.flatnonzero(f),*on]:
            e=sum(Y[i,j]*h[j] for j in range(q)); d=int(n[i])*((1/e if f[i] else 0)-mp.mpf(float(w[i])))
            for u in range(q):
                gr[u]+=d*Y[i,u]
                if f[i]:
                    for z in range(q): H[u,z]+=int(n[i])/e**2*Y[i,u]*Y[i,z]
        try: st_=mp.lu_solve(H,gr)
        except Exception: ok=False; break
        t=mp.mpf(1)
        while t>1e-20 and min(sum(Y[i,j]*(h[j]+t*st_[j]) for j in range(q)) for i in np.flatnonzero(f))<=0: t/=2
        h+=t*st_*(1 if t==1 else mp.mpf('.9'))
        if mp.norm(st_)<mp.mpf(10)**-30*mp.norm(h): break
    if not ok: continue
    kk=V@np.array([float(z) for z in h]); val_=F(kk)
    if best is None or val_>best[0]: best=(val_,st,X@kk)
print("best over the running units' sides",best)

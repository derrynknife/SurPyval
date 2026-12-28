# given ends: flat places of the likelihood in the two shapes with running / found failed units
import numpy as np,collections
from scipy.special import betaln,betainc,digamma
from scipy.optimize import minimize
def logs(a,b,y,up):
    v=betainc(b,a,1-y) if up else betainc(a,b,y); return np.log(np.maximum(v,1e-300))
def nll(p,E,R,F):
    a,b=np.exp(p); return -((a-1)*np.log(E).sum()+(b-1)*np.log1p(-E).sum()-E.size*betaln(a,b)+logs(a,b,R,1).sum()+logs(a,b,F,0).sum())
rng=np.random.default_rng(3);C=collections.Counter()
for t in range(1200):
    ne=rng.integers(1,4);nr=rng.integers(0,25);nf=rng.integers(0,25)
    shp=10**rng.uniform(-.7,1.2,2);E=np.clip(rng.beta(*shp,ne),1e-6,1-1e-6);R=np.clip(rng.beta(*10**rng.uniform(-.7,1,2),nr),1e-6,1-1e-6);F=np.clip(rng.beta(*10**rng.uniform(-.7,1,2),nf),1e-6,1-1e-6)
    ends=[]
    for s in rng.uniform(-3,4,(9,2)):
        r=minimize(nll,s,args=(E,R,F),method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-10,maxiter=2000))
        if np.max(np.abs(r.x))<12 and r.success and not any(np.max(np.abs(r.x-q))<1e-2 for q,_ in ends): ends.append((r.x,r.fun))
    C[len(ends)]+=1
    if len(ends)>1: print("two",E,R.size,F.size,ends)
print(C)

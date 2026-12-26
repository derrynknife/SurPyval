# BivariateTurnbull and interval-censored CompetingRisks: Theorem 3's ceiling over EVERY cell of the plane, by brute force
import numpy as np, time, warnings, surpyval as sp; warnings.simplefilter("ignore")
from surpyval.multivariate import BivariateTurnbull
rng=np.random.default_rng(20261231); t0=time.time(); k=0; st={}; worst=0; bad=0; none=0
def side(r):
    a,b=np.sort(r.integers(0,8,2))*1.; u=r.random()
    if u<.3: return a+1,a+1
    if u<.5: return a,np.inf
    if u<.6: return 0.,b+1
    return (a,b) if a<b else (a,a+1)
while time.time()-t0<45:
    n=int(rng.integers(2,14)); L=np.array([[side(rng),side(rng)] for _ in range(n)])
    try: m=BivariateTurnbull.fit(xl=L[:,:,0],xr=L[:,:,1])
    except Exception as e:
        none+=1
        if none<3: print(type(e).__name__,str(e)[:200])
        continue
    # positions: the numbers, and the open gaps after each
    v=np.unique(np.r_[0,L[np.isfinite(L)]]); pts=np.sort(np.r_[v,v[:-1]+.5*np.diff(v),v[-1]+1]) 
    def inside(j): l,r=L[:,j,0][:,None],L[:,j,1][:,None]; return np.where(l==r,pts==l,(pts>l)&(pts<=r))
    a,b=inside(0),inside(1); A=(a[:,:,None]&b[:,None,:]).reshape(n,-1).astype(float)
    Q=np.asarray(m.rectangles); W=np.ones((n,len(Q)),bool)
    for j in (0,1):
        l,r=L[:,j,0][:,None],L[:,j,1][:,None]; qa,qb=Q[None,:,j,0],Q[None,:,j,1]
        W&=np.where(l==r,(qa==qb)&(qa==l),np.where(qa==qb,(qa>l)&(qa<=r),(qa>=l)&(qb<=r)))
    pr=W@np.asarray(m.mass); st[m.maximum]=st.get(m.maximum,0)+1
    gap=max((A/pr[:,None]).sum(0).max()-n,0); k+=1; worst=max(worst,gap); bad+= gap>1.01e-6 and m.maximum=="verified"
print("two lifetimes",k,"worst ceiling over all cells",worst,"false",bad,"not taken",none,st)

import numpy as np, warnings, time, surpyval as sp, sys
from surpyval.univariate.regression.rank_aft.rank_aft import _smoothed_sums,_chol
from surpyval.univariate.regression.cox_aalen import cox_aalen as ca
warnings.simplefilter('ignore'); T=time.time(); n2=0;tot=0;ex=None
for seed in range(4000):
    if time.time()-T>25: break
    rng=np.random.default_rng(seed); n=int(rng.integers(6,14))
    x=np.round(rng.lognormal(0,1,n)+.05,2); Z=np.round(rng.normal(size=n)*rng.choice([1,3],n),1)[:,None]; c=(rng.random(n)<.3).astype(int)
    if c.sum()>n-3: continue
    try: m=sp.RankAFT.fit(x,Z,c=c,rank_weights='logrank')
    except Exception: continue
    if not m.converged or not np.isfinite(m._se[0]): continue
    Y,d,Zs,w=m._data; L=_chol(m._smoothing); tot+=1
    def U(g):
        s=_smoothed_sums(np.array([g]),Y,d,Zs,w,L); return float((s['U'][:,0]/s['R']).sum())
    g=np.linspace(-m.beta[0]-12*m._se[0],-m.beta[0]+12*m._se[0],241); u=np.array([U(v) for v in g])
    k=np.flatnonzero(np.sign(u[1:])!=np.sign(u[:-1]))
    if k.size>1:
        n2+=1
        if ex is None or n<len(ex[0]): ex=(x.tolist(),Z[:,0].tolist(),c.tolist(),g[k],m.beta,m._se,m._smoothing,u.min(),u.max())
print('logrank',tot,n2,ex)
T=time.time(); n2=tot=0; ex=None
for seed in range(4000):
    if time.time()-T>25: break
    rng=np.random.default_rng(seed); n=int(rng.integers(6,14))
    x=np.sort(np.round(rng.lognormal(0,1,n)+.05,3)); 
    if np.unique(x).size<n: continue
    A=np.round(rng.normal(size=n)*rng.choice([1,3],n),1); B=np.round(rng.normal(size=n)*rng.choice([1,3],n),1); c=(rng.random(n)<.3).astype(int)
    try: m=sp.CoxAalen.fit(x,np.column_stack([A,B]),additive=[0],c=c)
    except Exception: continue
    if not m.converged: continue
    X=np.column_stack([np.ones(n),A]); tm=np.unique(x[(c==0)&(x<=m.x[-1])]); tot+=1
    def U(b):
        try: return ca._pieces(x,c,np.ones(n),np.full(n,-np.inf),X,B[:,None],np.array([b]),tm)['U'][0]
        except Exception: return np.nan
    g=np.linspace(m.beta[0]-6,m.beta[0]+6,181); u=np.array([U(v) for v in g]); s=np.sign(u); k=np.flatnonzero((s[1:]*s[:-1]<0)&(abs(u[1:])+abs(u[:-1])>1e-6)&(abs(u[1:])<50)&(abs(u[:-1])<50))
    if k.size>1:
        n2+=1
        if ex is None or n<len(ex[0]): ex=(x.tolist(),A.tolist(),B.tolist(),c.tolist(),g[k],m.beta,u[k],u[k+1])
print('coxaalen',tot,n2,ex)

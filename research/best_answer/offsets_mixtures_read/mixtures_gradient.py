"""Mixtures of one-parameter families: own D scan (dense) and many-part EM-like search."""
import sys,time,warnings,collections,numpy as np,surpyval as sp
from scipy import stats
from scipy.special import gammaln
from surpyval.univariate.parametric._mixture_proof import prove_mixture,mixing_gains
warnings.simplefilter('ignore'); np.seterr(all='ignore')
rng=np.random.default_rng(int(sys.argv[1])); T=float(sys.argv[2]); C=collections.Counter(); mx=0;t0=time.time()
def L(f,lo,hi,r):  # rows x members, member by hazard rate r (Poisson mean)
    r=r[None,:]; lo=lo[:,None]; hi=hi[:,None]
    if f=='Poisson': return np.exp(lo*np.log(r)-r-gammaln(lo+1))
    if f=='Geometric': lo=np.where(lo==hi,lo-1,lo)
    if f=='Rayleigh': dens=2*r*lo*np.exp(-r*lo**2); lo2,hi2=lo**2,hi**2
    else: dens=r*np.exp(-r*lo); lo2,hi2=lo,hi
    rng_=np.where(np.isinf(hi2),np.exp(-r*lo2),np.exp(-r*lo2)*-np.expm1(-r*(np.where(np.isinf(hi2),0,hi2)-lo2)))
    return np.where((lo==hi),dens,rng_)
TO={'Exponential':lambda p:p,'Poisson':lambda p:p,'Rayleigh':lambda s:.5/s**2,'Geometric':lambda p:-np.log1p(-p)}
BACK={'Exponential':lambda r:r,'Poisson':lambda r:r,'Rayleigh':lambda r:(.5/r)**.5,'Geometric':lambda r:-np.expm1(-r)}
while time.time()-t0<T:
    f=str(rng.choice(['Exponential','Rayleigh','Geometric','Poisson'])); m=int(rng.integers(3,40)); k=int(rng.integers(2,4))
    sc=np.sort(10.**rng.uniform(-1,2.5,int(rng.integers(1,4)))); s=rng.choice(sc,m)
    x={'Exponential':rng.exponential(s),'Rayleigh':rng.rayleigh(s),'Geometric':rng.geometric(1/(1+s)).astype(float),'Poisson':rng.poisson(s*rng.choice([1,1,1000])).astype(float)}[f]
    if rng.random()<.2 and f in('Exponential','Rayleigh'): x=np.round(x)+1
    lo,hi=x.copy(),x.copy()
    if f!='Poisson' and rng.random()<.5:
        u=rng.random(m); hi[u<.2]=np.inf; lo[(u>.2)&(u<.3)]=0; hi[(u>.3)&(u<.4)]+=np.ceil(3*rng.random())
    unit=float(rng.choice([1,1,1e-6,1e6])) if f in('Exponential','Rayleigh') else 1.
    lo,hi=lo*unit,hi*unit
    n=np.ones(m) if rng.random()<.6 else rng.integers(1,9,m).astype(float)
    try: data=sp.SurpyvalData(xl=lo,xr=hi,w=n)
    except Exception: continue
    N=n; fin=np.r_[lo,hi]; fin=fin[np.isfinite(fin)&(fin>0)]
    if f=='Poisson': grid=np.exp(np.linspace(np.log(max(x.min(),1e-2))-14,np.log(x.max()+1)+3,60001))
    else:
        a=fin**2 if f=='Rayleigh' else fin; grid=np.exp(np.linspace(-np.log(a.max())-14,-np.log(a.min())+5,30001))
    if f=='Geometric': grid=np.r_[grid,40.]
    F=L(f,lo,hi,grid)
    def Dmax(w,p):
        M=L(f,lo,hi,TO[f](np.asarray(p,float).ravel()))@w; return float(((F*(N/M)[:,None]).sum(0)).max()-N.sum())
    # by hand
    r0=np.sort(rng.choice(grid[::50],k)); 
    w0=np.full(k,1/k)
    for _ in range(12):
        F0=L(f,lo,hi,r0)*w0; q=F0/F0.sum(1,keepdims=True); w0=(q*N[:,None]).sum(0)/N.sum()
        cand=np.exp(np.linspace(-.3,.3,13))[:,None]*r0[None]; r0=np.array([cand[np.argmax([(N*q[:,j])@np.log(np.maximum(L(f,lo,hi,np.array([v]))[:,0],1e-300)) for v in cand[:,j]]),j] for j in range(k)])
    if not np.all(w0>0) or not np.all(np.isfinite(w0)): continue
    o=prove_mixture(getattr(sp,f),data,w0,BACK[f](r0)); C[f,'direct',o is not None]+=1
    if o is not None:
        d=Dmax(o.w,o.params); mx=max(mx,d)
        if d>1e-6*1.01+1e-11*N.sum(): print('FALSE',d,o,f,lo.tolist(),hi.tolist(),n.tolist())
    if rng.random()<.9:
        try: z=sp.MixtureModel.fit(xl=lo,xr=hi,n=n.astype(int),dist=getattr(sp,f),m=2) if f!='Poisson' else sp.MixtureModel.fit(x,n=n.astype(int),dist=sp.Poisson,m=2)
        except Exception as e: C['fit err '+str(e)[:40]]+=1; continue
        C[f,z.maximum]+=1
        d=Dmax(z.w,z.params); 
        if z.maximum=='verified':
            mx=max(mx,d)
            if d>1.01e-6+1e-11*N.sum(): print('FALSE FIT',d,f,z.w,z.params,lo.tolist(),hi.tolist(),n.tolist())
            own=float(n@np.log(L(f,lo,hi,TO[f](z.params.ravel()))@z.w)); 
            if abs(own+z.neg_ll())>1e-7*max(1,abs(own)): print('LL',own,z.neg_ll())
        elif d<1e-7: C[f,'could be proven',]+=1
    one=getattr(sp,f).fit(xl=lo,xr=hi,w=n) if f!='Poisson' and rng.random()<.3 and (np.isfinite(hi)&(hi>lo.min())).any() else None
    if one is not None and one.maximum=='verified':
        g=mixing_gains(getattr(sp,f),data,float(one.params[0])); d=Dmax(np.ones(1),one.params); C['gains',g]+=1
        if (g is False and d>1.01e-6) or (g is True and d<1e-9*N.sum()): print('GAINS',g,d,f,lo.tolist(),hi.tolist(),n.tolist())
print(sys.argv[1],mx); [print('  ',a,b) for a,b in sorted(C.items(),key=str)]

# Theorem 12 in use: "verified" mixtures against EM from many starts with one part more; and data whose best law has a share at an end
import sys,time,warnings,numpy as np,surpyval as sp,collections
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng([12,int(sys.argv[1])]); t0=time.time(); C=collections.Counter(); worst=-9
def lik(d,x,c,r):  # rows by rates, ends allowed through very small and very large rates
    if d is sp.Poisson: 
        from scipy.special import gammaln; return np.exp(x[:,None]*np.log(r)-r-gammaln(x+1)[:,None])
    y=x**2 if d is sp.Rayleigh else x
    if d is sp.Geometric: f=np.exp(-r*(y[:,None]-1))*-np.expm1(-r)
    else: f=r*np.exp(-r*y[:,None])*(2*x[:,None] if d is sp.Rayleigh else 1)
    return np.where(c[:,None]==0,f,np.where(c[:,None]==1,np.exp(-r*y[:,None]),-np.expm1(-r*y[:,None])))
while time.time()-t0<50:
    d=[sp.Exponential,sp.Rayleigh,sp.Geometric,sp.Poisson][rng.integers(4)]; N=int(rng.integers(6,40)); s=np.where(rng.random(N)<.5,1.,rng.choice([5.,30.,200.]))
    if d is sp.Poisson: x=rng.poisson(s*2).astype(float); c=np.zeros(N,int)
    elif d is sp.Geometric: x=rng.geometric(1/(1+s)).astype(float); c=np.where(rng.random(N)<.2,rng.choice([1,-1],N),0)
    else: x=np.round(rng.exponential(s)+.05,2); c=np.where(rng.random(N)<.2,rng.choice([1,-1],N),0)
    if rng.random()<.3 and d is not sp.Poisson: c[-2:]=1; x[-2:]=np.ceil(x.max()*rng.choice([1,10,100]))
    try: m=sp.MixtureModel.fit(x,c=c,dist=d,m=2)
    except Exception as e: C[type(e).__name__]+=1; continue
    C[d.name,m.maximum]+=1
    if m.maximum!="verified": continue
    y=x**2 if d is sp.Rayleigh else np.maximum(x,1) ; r=np.r_[1e-12,np.geomspace(.01/y.max(),50/y[y>0].min(),1500),1e9 if d is not sp.Poisson else 1e6]
    if d is sp.Poisson: r=np.r_[1e-300,np.geomspace(1e-3,3*x.max()+3,1500)]
    f=np.nan_to_num(lik(d,x,c,r)); w=np.full(len(r),1/len(r))
    for _ in range(4000): w=w*(f.T@(1/(f@w)))/N
    rise=np.log(f@w).sum()+m.neg_ll(); worst=max(worst,rise); C["beaten by the grid"]+=rise>1e-6; C["weight at an end above 1e-6"]+=(w[0]+(w[-1] if d is not sp.Poisson else 0))>1e-6
print(sys.argv[1],{str(k):v for k,v in C.items()},"highest above a verified one",worst)

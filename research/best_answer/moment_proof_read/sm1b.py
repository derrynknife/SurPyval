# seeds 0-199 fixed first. Each proven fit beside a search of its own.
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, time, collections, copy
from scipy.optimize import minimize, root
from scipy.special import gammaln
F={"WA":sp.WeibullAFT,"WP":sp.WeibullPH,"LN":sp.LogNormalAFT,"LL":sp.AFT(sp.LogLogistic)}
cnt=collections.Counter(); worst=collections.defaultdict(float); T=0
for seed in range(200):
    r=np.random.default_rng([77,seed]); n=int(r.integers(4,80)); p=int(r.integers(1,4))
    if n<p+3: n=p+3
    Z=r.normal(size=(n,p))*np.exp(r.uniform(-4,4))+r.uniform(-1,1)*10**r.uniform(0,3)
    if seed%4==0: Z[:,0]=r.integers(0,2,n)
    x=np.exp(r.uniform(-10,10)+(Z-Z.mean(0))@(r.normal(size=p)/(Z.std(0)+1e-9)*.5))*r.weibull(np.exp(r.uniform(-1,3)),n)
    if seed%5==0: x=np.maximum(np.round(x/x.max()*10),1)
    N=r.integers(1,5,n) if seed%3==0 else np.ones(n,int)
    for nm,f in F.items():
        for how in("MOM","MPS"):
            try: m=f.fit(x,Z,n=N,how=how,center=bool(seed%2))
            except Exception as e: cnt[nm,how,"refused",repr(e)[:90]]+=1; continue
            t=time.time(); c=m.maximum_check(); T=max(T,time.time()-t); cnt[nm,how,c.status]+=1
            if c.status!="proven": print(seed,nm,how,c.status,c.why[:120]); continue
            if how=="MPS":
                # independent: product of spacings of the model's own F at its data
                a=np.asarray(m.phi_params); a=a/(m.dist_params[1] if nm=="WP" else 1)
                y=np.log(x)+(Z-Z.mean(0))@a
                if seed%5==0 or N.max()>1: continue
                y=np.sort(y); mu0,s0=y.mean(),y.std()
                G={"WA":lambda z:-np.expm1(-np.exp(z)),"WP":lambda z:-np.expm1(-np.exp(z)),"LN":__import__("scipy.special",fromlist=["x"]).ndtr,"LL":lambda z:1/(1+np.exp(-z))}[nm]
                def L(q):
                    u=(y-mu0-s0*q[0])/(s0*np.exp(q[1])); g=np.diff(np.r_[0,G(u),1.]); return -np.sum(np.log(g)) if (g>0).all() else 1e9
                b=min((minimize(L,q0,method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=9000,maxfev=9000)).fun for q0 in([0,0],[.4,-.3])))
                d=m.dist_params; cen=np.zeros(p) if getattr(m,"center",None) is None else np.asarray(m.center)
                sh=(Z.mean(0)-cen)@a
                loc,sc=(d[0],d[1]) if nm=="LN" else (np.log(d[0]),1/d[1])
                q=[(loc+sh*(-1)-mu0)/s0,np.log(sc/s0)]; q2=[(loc-mu0+sh)/s0,q[1]]; mine=min(L(q),L(q2)); cnt['cmp' if mine<1e8 else 'no digits']+=1; mine=mine if mine<1e8 else b
                worst["MPS short",nm]=max(worst["MPS short",nm],mine-b)
print(cnt); print(dict(worst),"slowest check",T)

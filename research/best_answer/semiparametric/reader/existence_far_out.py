# existence, hazards: True against the profile far out; False against the same; the cover against a grid of coefficients
import sys,time,warnings,numpy as np,surpyval as sp
from collections import Counter
from own import PH; from gen import make
from scipy.optimize import minimize
from autograd import value_and_grad
from surpyval.univariate.regression._baseline_exists import Answer
from surpyval.univariate.regression.proportional_hazards import _profile_cover as V
warnings.simplefilter("ignore"); np.seterr(all="ignore")
seed=int(sys.argv[1]); rng=np.random.default_rng(seed); K=1 if seed%2 else 2; C=Counter(); bad=[]; t0=time.time()
def prof(o,b):  # the best baseline at coefficients b (concave in the increments for one cause)
    m=int(o.keep.sum())*o.K; nb=b.size; f=value_and_grad(lambda u:-o.ll(__import__("autograd.numpy",fromlist=["x"]).concatenate([b,u]))); best=-np.inf
    # each cell's start in units of what the units are exposed to
    for j in range(2):
        def g(u):
            v,h=f(u); return (v,h) if np.isfinite(v) and np.all(np.isfinite(h)) else (1e12,np.zeros_like(u))
        u0=np.concatenate([np.full(o.keep.sum(),-np.log(max(1,o.keep.sum()))-np.median(o.Z@b[k*o.Z.shape[1]:(k+1)*o.Z.shape[1]])) for k in range(o.K)])+rng.normal(size=m)*j
        r=minimize(g,u0,jac=True,method="L-BFGS-B",bounds=[(-150,150)]*m,options=dict(maxiter=800,ftol=1e-14,gtol=1e-8)); best=max(best,-r.fun)
    return best
while time.time()-t0<50:
    late=rng.random()<.8; xl,xr,c,tl,Z,n,e=make(rng,late,K,1); X=np.column_stack([xl,xr]); n=np.minimum(n,7)
    if np.ptp(Z)==0: continue
    kw=dict(tl=tl) if late else {}
    if K>1: kw["e"]=np.where(e<0,None,np.array(["a","b"])[np.maximum(e,0)]).astype(object)
    try: m=(sp.IntervalCoxPH if K==1 else sp.CoxPH).fit(X,Z,c=c,n=n,**kw)
    except Exception as q: C["fit refused"]+=1; continue
    if type(m).__name__ not in("CoxNPMLEModel","IntervalCoxPHModel"): continue
    from surpyval.univariate.regression import _baseline_exists as BE
    a=(BE.interval_cox_exists if K==1 else BE.cox_exists)(m); C[a.exists,a.why[:22],m.maximum]+=1
    o=PH(xl,xr,c,tl,e,n,Z,K); B=np.ravel(m.beta if K==1 else m.betas)
    if np.isnan(B).any():
        v=[prof(o,np.full(K,t/np.ptp(Z))) for t in(-6,-1,0,1,6)]; C["aliased"]+=1; J=m.aliased
        if K==1 and max(v)-min(v)>1e-4: bad.append(("aliased, and it matters",v,m.log_likelihood,xl.tolist(),xr.tolist(),c.tolist(),tl.tolist(),Z.ravel().tolist(),n.tolist()))
        continue
    if a.exists is False: bad.append(("fitted though False",m.maximum))
    if a.exists is True:
        for k in range(K):
            for s in(-1,1):
                b=B.copy(); w=1/np.ptp(Z); v=[prof(o,np.where(np.arange(K)==k,B+s*t*w,B)) for t in(8,20)]
                if v[1]>m.log_likelihood+1e-3 or (v[1]>v[0]+1e-3 and v[1]>m.log_likelihood-.3): bad.append(("higher or rising far out",m.maximum,k,s,v,m.log_likelihood,xl.tolist(),xr.tolist(),c.tolist(),tl.tolist(),Z.ravel().tolist(),n.tolist(),e.tolist()))
    if K==1 and rng.random()<.8:
        q=V.check(m); C["cover",m.maximum,q.gap is not None]+=1
        if q.gap is not None:
            grid=np.r_[np.linspace(-6,6,13)*2/np.ptp(Z),q.beta]; top=max(prof(o,np.array([g])) for g in grid)
            C["fit below the cover"]+=m.log_likelihood<q.value-1e-5
            if top>q.value+q.gap+1e-6: bad.append(("cover beaten",top,q,xl.tolist(),xr.tolist(),c.tolist(),tl.tolist(),Z.ravel().tolist(),n.tolist()))
            if m.maximum=="verified" and m.log_likelihood<q.value-m.maximum_gap-1e-9: bad.append(("verified below the cover",m.log_likelihood,q))
print(seed,{str(a):int(b) for a,b in C.items()},"bad",len(bad),dict(Counter(b[0] for b in bad))); [print(str(b)[:520]) for b in bad[:4]]

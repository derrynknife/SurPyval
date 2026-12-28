# Additive hazards: only fits in which the shortened polish is really used; each is refitted with full steps. Seeds fixed first.
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys, pickle, time
import surpyval.univariate.regression.additive_hazards.additive_hazards_fitter as A
real=A._steps_after; hit=[0]
def short(res):
    v=real(res); hit[0]+= v is not None; return v
o=[]; tried=0; end=time.time()+float(sys.argv[3])
fams=("Weibull","Gompertz","Rayleigh","LogNormal","Gamma","Exponential")
for s in range(int(sys.argv[2]),10**6,3):
    if time.time()>end: break
    r=np.random.default_rng([105,s]); n=int(r.choice([8,15,30,80,200])); q=int(r.integers(1,5)); Z=np.round(r.uniform(0,2,(n,q)) if r.random()<.6 else r.integers(0,2,(n,q)).astype(float),2)
    k=10**r.uniform(-1,3); x=k*r.weibull(r.choice([.7,1.2,2.5,6]),n)/(1+Z@r.uniform(-.2,.8,q).clip(-.2/q))+1e-3*k; d={}; w=int(r.integers(4))
    if w==1: d=dict(tl=x*r.uniform(0,.8,n))
    if w==2: d=dict(tl=x*r.uniform(0,.8,n),tr=x*r.uniform(1.05,4,n))
    d["c"]=(r.random(n)<r.choice([0,.3])).astype(int)
    if w==3: x=np.c_[x,x*r.uniform(1.05,1.5,n)]; d["c"]=np.full(n,2)
    for nm in fams:
        def fit():
            t=time.time()
            try: m=sp.AH(getattr(sp,nm)).fit(x,Z=Z,**d); return float(m.neg_ll()),str(m.maximum),time.time()-t
            except Exception as e: return repr(e)[:90],"",time.time()-t
        hit[0]=0; A._steps_after=short; a=fit(); tried+=1
        if hit[0]:
            A._steps_after=lambda res:None; o.append((s,nm,n,q,w,hit[0],a,fit()))
            pickle.dump((tried,o),open(sys.argv[1],"wb"))
pickle.dump((tried,o),open(sys.argv[1],"wb"))

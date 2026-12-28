import sys, pickle, warnings, numpy as np, platform
warnings.simplefilter("ignore"); np.seterr(all="ignore")
from surpyval.utils import autograd_gamma_compat as ag, saddle_point as sp
from surpyval.univariate.parametric.distributions import _temme as T, _stable as St, generalized_f as G
import surpyval as surv, autograd.numpy as anp
from autograd import grad, hessian, jacobian, make_vjp
out={}; ag._CF_TERMS=1500
def put(k,f):
    try: v=f()
    except Exception as e: v=("ERR",type(e).__name__,str(e)[:80])
    if isinstance(v,tuple) and v and not isinstance(v[0],str): v=[ (np.shape(q),np.asarray(q,dtype=float).tobytes(),type(q).__name__) for q in v]
    elif not isinstance(v,tuple): v=(np.shape(v),np.asarray(v,dtype=float).tobytes(),type(v).__name__)
    out[k]=v
SZ=[(),(1,),(2,),(7,),(15,),(16,),(17,),(4,4),(3,6),(63,),(64,),(65,),(8,8),(5,13),(200,),(0,)]
rng=np.random.default_rng(777)
SP=[0.0,1.0,np.nan,np.inf,-1.0,-0.0,1e-300,1e300,5e-324]
for r in range(60):
  for s in SZ:
    k=(r,s)
    a=10**rng.uniform(-8,12,s); b=10**rng.uniform(-8,12,s)
    x=np.minimum((a+1)/(a+b+2)*rng.uniform(0,1.3,s),1.0)
    if r%4==1 and np.size(x):
        for arr in (a,b,x):
            arr=np.asarray(arr)
            if arr.ndim: arr.flat[rng.integers(arr.size)]=SP[rng.integers(9)]
    terms=[None,20,3,1,300][r%5]
    put(("cf",)+k,lambda:ag.beta_cf(a,b,x,terms))
    put(("cfb",)+k,lambda:ag.beta_cf(float(np.ravel(a)[0]) if np.size(a) else 1.,b,x))
    if r%6==0: put(("cfi",)+k,lambda:ag.beta_cf(3,np.arange(1,1+max(np.size(b),1)),x if np.size(x)==np.size(b) and np.ndim(x)==1 else .2))
    y=10**rng.uniform(-6,0,s)
    for nm in ("abetaincln","abetainc","abetainccln"):
        if hasattr(ag,nm): put((nm,)+k,lambda:getattr(ag,nm)(a,b,x))
    n=10**rng.uniform(-3,9,s); m=n*np.exp(rng.normal(size=s)*10**rng.uniform(-8,.6))
    if r%4==1 and np.ndim(n) and np.size(n): n.flat[0]=SP[r%9]; m.flat[-1]=SP[(r+3)%9]
    put(("bd0",)+k,lambda:sp.bd0(n,m)); put(("stir",)+k,lambda:sp.stirlerr(n))
    put(("bd0i",)+k,lambda:sp.bd0(np.asarray(n if np.ndim(n)==0 else np.nan_to_num(n,posinf=9,neginf=1)).astype(np.int64),abs(m)+1))
    eta=rng.uniform(-1.2,1.2,s); Q=rng.uniform(-.2,.2) if r%2 else rng.uniform(-.2,.2,s)
    if r%7==1 and np.ndim(eta) and np.size(eta): eta.flat[0]=SP[r%9]
    w=rng.normal(size=s)*10**rng.uniform(-6,2)
    if r%7==2 and np.ndim(w) and np.size(w): w.flat[0]=[np.inf,-np.inf,np.nan,0][r%4]
    put(("sum",)+k,lambda:T._sum(eta,Q)); put(("h",)+k,lambda:T.h(w)); put(("st",)+k,lambda:T.small_tail(w,Q)); put(("lb",)+k,lambda:T._log_bracket(w,Q))
    put(("l1",)+k,lambda:St.log1mexp(n,np.log(n))); put(("sfp",)+k,lambda:St.softplus(w))
    put(("hint",)+k,lambda:T.h(np.asarray(np.round(np.nan_to_num(w,posinf=3,neginf=-3))).astype(int)))
    if np.size(w) and r%5==0:
        g=np.nan_to_num(w,posinf=2,neginf=-2)
        put(("gh",)+k,lambda:make_vjp(T.h)(g)[0](np.ones(s)))
        put(("gst",)+k,lambda:make_vjp(lambda q:T.small_tail(g,q)[0].sum() if np.ndim(g) else T.small_tail(g,q)[0])(.05)[0](1.))
    X=np.exp(rng.normal(size=s)*10**rng.uniform(-1,1))
    if r%3==1 and np.ndim(X) and np.size(X): X.flat[0]=[0.,np.inf,np.nan,-1][r%4]
    p=(rng.normal(),10**rng.uniform(-2,1),[rng.normal()*10**rng.uniform(-3,3),0.0,-0.0,1,-2.0][r%5 if r%2 else 0],10**rng.uniform(-13,4) if r%11 else 0.0)
    for nm in ("sf","ff","df","hf","Hf","log_sf","log_ff","log_df"):
        put(("GF",nm)+k,lambda:getattr(surv.GeneralizedF,nm)(X,*p))
    if np.size(X): put(("GFi",)+k,lambda:surv.GeneralizedF.log_sf(3,1,2,1,1)); put(("GFq",)+k,lambda:surv.GeneralizedF.qf(np.clip(y,0,1),*p)) if r%10==0 else None
    if np.size(X) and np.isfinite(X).all() and (X>0).all() and np.size(X)<70 and r%4==0:
        for nm in ("log_sf","log_ff","log_df"):
            f=lambda v:anp.sum(getattr(surv.GeneralizedF,nm)(X,*v))
            put(("GFg",nm)+k,lambda:grad(f)(np.array(p,float)))
            if np.size(X)<8 and r%12==0: put(("GFh",nm)+k,lambda:hessian(f)(np.array(p,float)))
    kk=np.floor(10**rng.uniform(0,4,s))
    put(("NB",)+k,lambda:surv.NegativeBinomial.log_sf(kk,3.7*10**(r%5),0.3)); put(("NBd",)+k,lambda:surv.NegativeBinomial.log_df(kk,3.7*10**(r%5),0.3))
    put(("Ga",)+k,lambda:surv.Gamma.log_sf(kk,10.**(r%9),1.)); put(("Gaf",)+k,lambda:surv.Gamma.log_ff(kk,10.**(r%9),1.))
    put(("GG",)+k,lambda:surv.GeneralizedGamma.log_sf(X,.3,.5+r,1.2)); put(("Be",)+k,lambda:surv.Beta.log_sf(y,10.**(r%7),3.)); 
pickle.dump(out,open(sys.argv[1],"wb")); print(len(out), sum(1 for v in out.values() if v[0]=="ERR"))

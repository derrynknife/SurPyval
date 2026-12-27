"""Fits at ac5b94fb0 and with the limits of groups, and is each limit said reached by members? python rg.py SEED SETS OUT"""
import pickle,sys,time,warnings,numpy as np,surpyval as sp
from scipy.optimize import minimize
import surpyval.univariate.regression._fit_skeleton as FS
seed,sets,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; rng=np.random.default_rng([seed,2400]); inf=np.inf; res={}; np.seterr(all="ignore")
K=["WeibullPH","WeibullAFT","ExponentialPH","PH:Gumbel","PH:Gompertz","PH:Gamma","AFT:Gompertz","AFT:LogLogistic","PO:LogLogistic","PO:Logistic","AFT:Gumbel","AFT:Logistic","AH:Weibull","AH:Gompertz","AFT:Gamma","PO:Gamma"]
got=[]
if hasattr(FS,"as_failures_become_rare"):
    import surpyval.univariate.regression._rare_groups as RG
    p0=FS.as_failures_become_rare; tm=[0.]
    def w(kind,dist,data,params):
        t=time.time(); g=p0(kind,dist,data,params); tm[0]+=time.time()-t; got.append((g,data,np.array(params))); return g
    FS.as_failures_become_rare=w
def climb(f,data,at,k,pos):
    """the highest that members come to, from many starts, in logs"""
    own=np.random.default_rng(3); g=lambda u:(lambda v:v if np.isfinite(v) else 1e10)(float(f.neg_ll(data,*[np.exp(v) if i<k and pos[i] else v for i,v in enumerate(u)])))
    u0=np.array([np.log(max(v,1e-300)) if i<k and pos[i] else v for i,v in enumerate(at)]); b=np.inf
    for j in range(10):
        u=u0+(own.normal(0,[0,.5,2,5,10][j%5],len(u0)) if j else 0)
        for _ in range(3):
            r=minimize(g,u,method="Nelder-Mead",options=dict(maxiter=1500,xatol=1e-7,fatol=1e-10,adaptive=True)); u=r.x
        b=min(b,r.fun)
    return -b
for i in range(sets):
    n=int(rng.integers(5,14)); q=i%3
    Z=(rng.integers(0,2,(n,1))*1. if q==0 else rng.integers(0,3,(n,1))*1. if q==1 else rng.normal(size=(n,1+(i%2))).round(1))
    if np.ptp(Z[:,0])==0: Z[0,0]+=1
    x=np.round(np.exp(rng.normal(1.2,rng.choice([.4,.9]),n)),2)+.01; part=rng.choice([1.,.8,.5]); wide=rng.choice([.05,.4,1.5])
    tr=np.where(rng.random(n)<part,np.round(x*(1+wide*rng.random(n)),2)+.01,inf); tl=np.where(rng.random(n)<rng.choice([0,.5]),np.round(x*rng.uniform(.2,.95,n),3),-inf)
    shut=np.round(x*(1+rng.choice([.05,.4,1.5])*rng.random(n)),2)+.01
    tr=shut if i%2 else np.where(Z[:,0]==Z[0,0],shut,inf)
    c=np.where(rng.random(n)<.15,1,0); cnt=rng.integers(1,6,n)
    for nm in (K[i%16],K[(i+5)%16],K[(i+10)%16]):
        a,_,b=nm.partition(":"); f=getattr(sp,a)(getattr(sp,b)) if b else getattr(sp,a); got.clear(); t=time.time()
        if got is not None and "tm" in globals(): tm[0]=0.
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: m=f.fit(x,Z=Z,c=c,n=cnt,tl=tl,tr=tr); r=dict(p=np.array(m.params,float),v=-float(m.neg_ll()),m=m.maximum,ex=m.maximum_exists,e="")
            except Exception as e: r=dict(p=None,v=None,m=type(e).__name__,ex=None,e=str(e)[:150])
        r["t"]=time.time()-t; r["share"]=tm[0]/r["t"] if "tm" in globals() else 0; r["w"]=[str(z.message) for z in W if "encountered" not in str(z.message)]; r["d"]=(x,Z,c,cnt,tl,tr)
        g=got[-1] if got else None; r["lim"]=None if g is None or g[0] is None else (g[0].limit.log_likelihood,g[0].coefficients,g[0].baseline)
        if r["lim"] is not None and r["v"] is not None and r["m"] in("no finite maximum","local maximum"):
            pos=[z[0]==0 for z in f.dist.bounds]; r["reach"]=climb(f,g[1],g[2],len(pos),pos)
        res[i,nm]=r
    if i%10==0: pickle.dump(res,open(out,"wb"))
pickle.dump(res,open(out,"wb"))

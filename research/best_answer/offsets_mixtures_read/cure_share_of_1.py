import warnings,sys,time,collections,numpy as np,surpyval as surv
from scipy.optimize import minimize
from surpyval.univariate.regression.distributional import _by_univariate as B
warnings.simplefilter('ignore'); np.seterr(all='ignore'); C=collections.Counter()
def mk(rng,n=60,cured=0.,fu=8.):
    Z=(rng.random(n)<.5).astype(float); t=rng.weibull(2.,n)*6*np.exp(.4*Z); t=np.where(rng.random(n)<cured,np.inf,t); return np.minimum(t,fu),(t>fu).astype(int),Z[:,None]
def dat(x,c,Z,n=None):
    d=surv.SurpyvalData(x,c,n=n,group_and_sort=False); d.add_covariates(Z); return d
x,c,Z=mk(np.random.default_rng(3),cured=.35,fu=16.)
print('held at a value other than 0:')
for nm,life in (('Exponential','failure_rate'),('LogNormal','mu')):
    d=getattr(surv,nm); b=surv.MixtureCure(d,covariates={life:[0]}).fit(x,Z,c=c).model; coef=b._coefficient_names(None); print(nm,coef)
    for seed in range(6):
        X,CC,ZZ=mk(np.random.default_rng(seed)); D=dat(X,CC,ZZ); k=len(d.parameter_names)
        st=np.r_[d.fit(X,c=CC).params,.999]; o=B.best_at_one(b,D,{coef[0]:5.0},st)
        if o is not None:
            true=lambda p:-float(b.neg_ll(D,*p,1.0,5.0)); print('  seed',seed,'claimed params',o.params,'short_by',o.short_by,'; its likelihood with the coefficient held at 5:',true(o.params),' at 0:',-float(b.neg_ll(D,*o.params,1.0,0.0))); break
t0=time.time(); rng=np.random.default_rng(1301)
print('bounds, members inside:')
while time.time()-t0<55:
    nm=str(rng.choice(['Exponential','LogNormal','Gamma','Weibull'])); d=getattr(surv,nm); life={'LogNormal':'mu','Gamma':'beta'}.get(nm,d.parameter_names[0])
    if (nm,) not in C: b=surv.MixtureCure(d,covariates={life:[0]}).fit(x,Z,c=c).model; C[(nm,)]=b
    b=C[(nm,)]; X,CC,ZZ=mk(rng,int(rng.integers(15,90)),float(rng.choice([0,0,.1])),float(rng.choice([4.,6.,8.,12.,40.]))); w=rng.integers(1,5,len(X)); D=dat(X,CC,ZZ,w); k=len(d.parameter_names)
    try: o=B.best_at_one(b,D,{},np.r_[d.fit(X,c=CC,n=w).params,.999,0.])
    except Exception as e: C['err '+type(e).__name__+str(e)[:50]]+=1; continue
    C[nm,o is not None]+=1
    if o is None: continue
    L=lambda q,p:-float(b.neg_ll(D,*np.insert(q,k,p))); top=L(o.params,1.0)
    for j in range(3):
        f=lambda u:(lambda v:-v if np.isfinite(v) else 1e10)(L(np.r_[o.params[:k]*np.exp(np.clip(u[:k],-9,9)) if nm!='LogNormal' else np.r_[o.params[0]+u[0],o.params[1]*np.exp(np.clip(u[1],-9,9))],o.params[k:]+u[k:-1]],1/(1+np.exp(-u[-1]))))
        r=minimize(f,rng.normal(size=k+2)*[.3]*(1) if False else np.r_[rng.normal(size=k+1)*.4,rng.uniform(-1,4)],method='Nelder-Mead',options=dict(maxiter=600)); C['search']+=1
        if -r.fun>top+o.short_by+1e-8: print('ABOVE',nm,-r.fun-top,o,X.tolist(),CC.tolist())
print({k:v for k,v in C.items() if not (isinstance(k,tuple) and len(k)==1)})

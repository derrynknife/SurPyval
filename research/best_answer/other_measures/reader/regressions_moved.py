import warnings,numpy as np,surpyval as sp
from surpyval.univariate.regression import _measure_proof as M
warnings.simplefilter("ignore"); rng=np.random.default_rng(2)
Z=rng.normal(size=(40,2)); x=rng.weibull(1.5,40)*np.exp(-.3*Z[:,0]); c=(rng.random(40)<.2).astype(int)
m=sp.AdditiveHazards.fit(x,Z,c=c); g=M.additive_hazards_gap(m); b=m.beta.copy()
for h in (0,1e-3,.1,5): m.beta=b+h; print("additive moved",h,(lambda q:(q.status,q.why[-60:]))(m.maximum_check()))
# CoxAalen: groups
g=rng.integers(0,3,40).astype(float); W=np.column_stack([g==1,g==2,Z[:,0]]).astype(float)
m=sp.CoxAalen.fit(x,W,c=c,additive=[0,1]); print("coxaalen",(lambda q:(q.status,q.why[-60:]))(m.maximum_check()),m.beta)
b=m.beta.copy(); 
for h in (1e-4,.1,1): m.beta=b+h; print("  moved",h,(lambda q:(q.status,q.why[-60:]))(m.maximum_check()))
m=sp.QuantileRegression.fit(x,Z[:,:1],c=c); print("quantile",(lambda q:(q.status,q.why[-60:]))(m.maximum_check()))
# dual residual
ls=[]; o=M._dual
def d(X,y,a,cc,gg):
    r=o(X,y,a,cc,gg)
    if r is not None: ls.append(np.abs(X.T@r-gg).max()/(1+np.abs(gg).max()))
    return r
M._dual=d
for s in range(12):
    n=int(rng.integers(10,60)); Q=rng.normal(size=(n,2))*[1,rng.choice([1,1e-6,1e6])]; y=np.exp(rng.normal(size=n)*3)
    try: M.level_gaps(sp.QuantileRegression.fit(y,Q,c=(rng.random(n)<.3).astype(int)))
    except Exception as e: print(repr(e)[:80])
print("dual off its equations at most",max(ls),len(ls))

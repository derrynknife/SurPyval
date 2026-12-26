import warnings,sys,numpy as np,surpyval as sp
np.seterr(all="ignore")
def go(tag,q,x,Z,c,**kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=getattr(sp,q).fit(x,Z,c=c,**kw); return m.maximum
        except Exception as e: return type(e).__name__
def line(tag,x,Z,c,qs):
    for q in qs: print(tag,q,{k:go(tag,q,x,Z,c,**v) for k,v in dict(plain={},p0=dict(penalizer=0.),p1em12=dict(penalizer=1e-12),p1em6=dict(penalizer=1e-6),p1=dict(penalizer=.1)).items()},flush=True)
r=np.random.default_rng(4); n=300; z=r.normal(size=n); e=r.normal(size=n)
x=np.round(np.exp(-.5*z+.5*r.gumbel(size=n))*10,3)+.01; c=(r.random(n)<.2).astype(int)
for k in (3,4,5,6,7,8): line(f"alike 1e-{k}",x,np.c_[z,z+10.**-k*e],c,("CoxPH","ProportionalOdds","WeibullPH","LogNormalAFT"))
for N,ev in ((3000,2),(30000,2),(100000,3)):
    Z=r.normal(size=(N,1)); X=np.round(r.random(N)*100,2)+1; C=np.ones(N,int); C[:ev]=0; X[:ev]=[20.,40.,60.][:ev]; line(f"rare {ev} of {N}",X,Z,C,("CoxPH","WeibullPH") if N>3000 else ("CoxPH","ProportionalOdds","WeibullPH","LogNormalAFT"))
B=(r.random(2000)<.002).astype(float)[:,None]; B[:2]=1; X=np.round(r.weibull(1.5,2000)*10,3)+.01; C=(r.random(2000)<.3).astype(int); line("a covariate at 1 for %d of 2000"%B.sum(),X,B,C,("CoxPH","ProportionalOdds","WeibullPH","LogNormalAFT"))

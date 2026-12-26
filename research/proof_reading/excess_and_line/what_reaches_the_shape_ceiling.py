"""What reaches the ceiling over every shape: each call that its theorems do not cover must be refused before."""
import warnings, numpy as np, surpyval as sp
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as sc, _peak as pk
warnings.simplefilter("ignore")
r=np.random.default_rng(3); n=30; x=5*r.weibull(1.5,n)+.05; Z=(np.arange(n)%2)[:,None]*1.; c=(r.random(n)<.2).astype(int)
B=dict(x=x,Z=Z,c=c)
def go(t,F=sp.WeibullAH,**k):
    try: m=F.fit(**{**B,**k})
    except Exception as e: print(t,"| fit:",type(e).__name__,str(e)[:90]); return
    q=sc.rows_of(m); o=pk._over_every_shape(m); f=m.maximum_check()
    print(t,"| rows:",q if isinstance(q,str) else "given","| over shapes:",None if o is None else (o.status,o.gap),"| exists",m.maximum_exists,"| check",f.status,f.gap,f.theorem)
go("plain"); go("weights",w=r.uniform(.5,2,n)); go("counts",n=r.integers(1,4,n)); go("center",center=True)
go("held 0",fixed={"coef_0":0.}); go("held .01",fixed={"coef_0":.01}); go("held beta",fixed={"beta":1.5})
go("late entry",tl=x*.3); go("window",tr=x+3)
c2=c.copy(); c2[0]=-1; go("found failed",c=c2); xi=np.c_[x,x]; xi[1,1]+=1; c3=c.copy(); c3[1]=2; go("interval",x=xi,c=c3)
x0=np.r_[x,0.]; go("running at 0",x=x0,c=np.r_[c,1],Z=np.r_[Z,[[1.]]]); go("two alike",Z=np.c_[Z,Z])
for F in ("GumbelAH","LogNormalAH","ExponentialAH","NormalAH","GammaAH"): go(F,getattr(sp,F))
print()
i=np.argmax(x); Z=Z.copy(); Z[i]=0; B=dict(x=x,Z=Z,c=c); go("last balanced"); go("last balanced, running at 0",x=np.r_[x,0.],c=np.r_[c,1],Z=np.r_[Z,[[-1.]]]); go("last balanced, weights",w=r.uniform(.5,2,n)); go("last balanced, held 0",fixed={"coef_0":0.}); go("last balanced, Gumbel",sp.GumbelAH)

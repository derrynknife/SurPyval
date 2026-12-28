import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _far_windows as F
f=F.ll_far_out; mode=[1]; F.ll_far_out=lambda *a:f(*a) if mode[0] else None
x=np.array([1.,5.,6.,7.]); c=[1,0,0,0]; t=np.array([[.5,2.],[4.,10],[4.,10],[4.,10]])
d=sp.SurpyvalData(x,c=c,t=t)
for nm,p in(("Weibull",(2e6,3.)),("Weibull",(5.,3.)),("LogLogistic",(9.,3e4)),("LogNormal",(9.,.05)),("LogNormal",(2.,.3))):
    D=getattr(sp,nm)
    for g in (.4,1.5,1.99,2.,3.,3.9):
        r=[]
        for md in(1,0): mode[0]=md; r.append(float(D._neg_ll_func(d,*p,g,0.,1.)))
        print(nm,p,"offset",g,"neg ll new %r old %r"%tuple(r),"" if g<2 else "(impossible: the first unit failed in (1, 2])")
for nm in("Weibull","LogLogistic","LogNormal"):
    for md in(1,0):
        mode[0]=md
        try: m=getattr(sp,nm).fit(x,c=c,t=t,offset=True); print(nm,"new" if md else "old","gamma",m.gamma,m.params,m.maximum,float(m.neg_ll())); print("   gamma bound",m.param_cb("gamma",method="lr"))
        except Exception as e: print(nm,md,type(e).__name__,str(e)[:200])

"""Rows at the last failure A may be moved DOWN by d in the code (_signs asks nothing there); Theorems A1 and A11 ask d'Z >= 0 at every one."""
import numpy as np, warnings, mpmath as mp; warnings.simplefilter("ignore")
import surpyval.univariate.regression as R
for nm,x,Z in (("WeibullAH",[1,2,2.5,3.],[1,1,2,-1.]),("GammaAH",[1,2,2.5,3.],[1,1,2,-1.]),("NormalAH",[1,2,2.5,3.],[1,1,2,-1.])):
    try: m=getattr(R,nm).fit(np.array(x),np.array(Z)[:,None]); print(nm,m.maximum,m.maximum_exists)
    except Exception as e: print(nm,type(e).__name__,str(e)[:150])
# the likelihood along the path (Weibull, alpha = 3, H* = 1): d = 1 leaves the support at A (1 - 3 < 0); d = 0.1 does not
x=[mp.mpf(v) for v in (1,2,2.5,3)]; Z=[1,1,2,-1]
def ll(b,d):
    t=mp.mpf(0)
    for v,z in zip(x,Z):
        H=(v/3)**b+v*d*z; h=b/v*(v/3)**b+d*z
        if H<0 or h<=0: return None
        t+=mp.log(h)-H
    return t
for d in (1,.1): print("d",d,[None if (q:=ll(b,mp.mpf(d))) is None else mp.nstr(q,6) for b in (1e2,1e4,1e8,1e16)])

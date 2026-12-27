import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.univariate.regression import _optima as o
i=[1,1,2,2,3,3,4,5,6]; xl=[0,3,0,2,0,5,0,0,0]; xr=[3,7,2,9,5,12,6,8,15]; c=[1,0,1,0,1,1,0,0,1]; Z=[[0.],[1.],[1.],[0.],[0.],[1.],[1.],[0.],[1.]]
m=sp.WeibullAFT.fit_tvc(i=i,xl=xl,xr=xr,Z=Z,c=c)
d=m.data; print(type(d).__name__,[k for k in vars(d)] if hasattr(d,"__dict__") else ""); print("x",np.asarray(d.x).tolist(),"tl",np.asarray(d.tl).tolist(),"c",np.asarray(d.c).tolist(),"Z",np.asarray(d.Z).ravel().tolist())
A,B,G=m.params; print("params",m.params,"neg_ll",m.neg_ll())
def acc(A,B,G):   # by hand: accelerated age built up along the history (either sign of the coefficient)
    out={}
    for s in (1,-1):
        ll=0
        for u in set(i):
            r=[k for k in range(len(i)) if i[k]==u]; a=0
            for k in r: a+=(xr[k]-xl[k])*np.exp(s*G*Z[k][0])
            k=r[-1]; ll-=(a/A)**B
            if c[k]==0: ll+=np.log(B/A)+(B-1)*np.log(a/A)+s*G*Z[k][0]
        out[s]=-ll
    return out
def rows(A,B,G):  # as if each row were a late entry with its own covariate all along (Theorem 10's form)
    out={}
    for s in (1,-1):
        ll=0
        for k in range(len(i)):
            f=np.exp(s*G*Z[k][0]); ll-=(xr[k]*f/A)**B-(xl[k]*f/A)**B
            if c[k]==0: ll+=np.log(B/A)+(B-1)*np.log(xr[k]*f/A)+np.log(f)
        out[s]=-ll
    return out
print("history",acc(A,B,G)); print("rows",rows(A,B,G)); print(repr(o.one_at_most(m)))
chk=m.maximum_check(); print(chk); print(m.maximum_exists)

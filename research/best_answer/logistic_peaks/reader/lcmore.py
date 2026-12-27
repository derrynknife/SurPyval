import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters import _logistic_ceiling as C,_logistic_peaks as P
inf=np.inf
def say(n,f):
    try: m=f(); print(n,m.maximum,m.maximum_gap,m.params, m.maximum_check().status)
    except Exception as e: print(n,type(e).__name__,str(e)[:120])
x=[4.,6,7,9,12,15]; tl=[1,2,3,1,5,6]
say("a failure at the end of its window",lambda:sp.LogLogistic.fit(x,tl=tl,tr=[inf,6,inf,inf,inf,inf]))
say("one unit with a weight of 1e6",lambda:sp.LogLogistic.fit(x,tl=tl,n=[1,1,10**6,1,1,1]))
say("ranges 1e-7 wide, 1e6 units",lambda:sp.LogLogistic.fit(np.c_[x,np.array(x)*(1+1e-7)],c=[2]*6,tl=tl,n=[10**6]*6))
say("held",lambda:sp.LogLogistic.fit(x,tl=tl,fixed={"beta":2.}))
say("only found failed, by right windows",lambda:sp.LogLogistic.fit(x,c=[-1]*6,tr=[8,9,10,20,30,40]))
say("only running, late",lambda:sp.LogLogistic.fit(x,c=[1]*6,tl=tl))
t=np.array([1e-9,1e-5,.99e-4]); print("_curl beside the exact 1-t^2/12:",C._curl(t)-(1-t**2/12))

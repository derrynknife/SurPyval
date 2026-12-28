import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters import _truncated_maximum as T, windowed_proof as W
import sys
x=[2.,3,5,7,4,8.5]; c=[0,0,0,0,0,0]
for nm in("Normal","Logistic","Gumbel","GumbelLEV"):
    D=getattr(sp,nm)
    for tl in(0.,-np.inf):
        def rows(E): return T.truncated_rows(D,sp.SurpyvalData(x=x,c=c,t=np.c_[np.full(6,tl),np.full(6,E)]))
        def ll(E,p): return T.likelihood_at(D,sp.SurpyvalData(x=x,c=c,t=np.c_[np.full(6,tl),np.full(6,E)]),p,1.)
        good=D.fit(x,t=np.c_[np.full(6,tl),np.full(6,1e18)]); print("==",nm,"tl",tl,"| fit at 1e18:",good.params.round(4),good.maximum,"| maximum_check",good.maximum_check().status,"| never:",D.fit(x,t=np.c_[np.full(6,tl),np.full(6,np.inf)]).maximum_check().status)
        v=W.check_fit(D,sp.SurpyvalData(x=x,c=c,t=np.c_[np.full(6,tl),np.full(6,1e18)]),good.params); print("   check_fit of the right answer:",v)
        try: w=D.fit(x,t=np.c_[np.full(6,tl),np.full(6,8.500001)])
        except Exception as e: print("   (cut at the last age:",type(e).__name__,")"); continue
        v=W.check_fit(D,sp.SurpyvalData(x=x,c=c,t=np.c_[np.full(6,tl),np.full(6,1e18)]),w.params); print("   check_fit of a WRONG answer",w.params.round(4),"ll %.4f against %.4f:"%(ll(1e18,w.params),ll(1e18,good.params)),v)

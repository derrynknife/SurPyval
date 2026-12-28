# windowed_proof.check_fit with an end at 1e6: of the right answer and of the best answer for windows cut at the last age
import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters import _truncated_maximum as T, windowed_proof as W
x=[2.,3,5,7,4,8.5]
for nm in("Normal","Logistic","Gumbel","GumbelLEV"):
    D=getattr(sp,nm); t=lambda E:np.c_[np.full(6,-np.inf),np.full(6,E)]
    for E in(1e4,1e6,1e9):
        d=sp.SurpyvalData(x=x,t=t(E)); m=D.fit(x,t=t(E)); w=D.fit(x,t=t(8.500001)); f=lambda p:round(-float(D._neg_ll_func(d,*p,0.,0.,1.)),4)
        print(nm,"%g"%E,"right",f(m.params),W.check_fit(D,d,m.params)[:3],"| wrong",f(w.params),W.check_fit(D,d,w.params)[:3],"| user:",m.maximum,m.maximum_check().status)

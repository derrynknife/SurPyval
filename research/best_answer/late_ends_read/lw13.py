import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters import windowed_proof as W
D=sp.Gompertz; x=[2.,3,5,7,4,8.5]
for c,tl in(([0]*6,0.),([0,0,1,0,0,1],0.)):
  for E in(1e3,1e6,1e18,np.inf):
    d=sp.SurpyvalData(x=x,c=c,t=np.c_[np.full(6,tl),np.full(6,E)]); m=D.fit(d.x,c=c,t=np.c_[np.full(6,tl),np.full(6,E)]); q=m.maximum_check(); print(c,"%g"%E,m.params.round(5),m.maximum,q.status,"right:",W.check_fit(D,d,m.params)[:3])
    try: w=D.fit(x,c=c,t=np.c_[np.full(6,tl),np.full(6,8.500001)]); print("     wrong",w.params.round(4),"ll",round(-float(D._neg_ll_func(d,*w.params,0.,0.,1.)),4),"against",round(-float(m.neg_ll()),4),W.check_fit(D,d,w.params)[:3])
    except Exception as e: print("     ",type(e).__name__)

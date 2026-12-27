import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from autograd import grad
# LogNormal and others, covariate so large that phi*x is out of the doubles: x at the end of its window
for nm,v in(("LogNormal",(0.3,.5)),("Weibull",(2.,1.5)),("LogLogistic",(2.,1.5))):
  for kind in("AFT","PH","PO"):
    f=getattr(sp,kind)(getattr(sp,nm)) 
    for end,b in((1e-200,-600.),(1e-250,-800.),(1e-3,-900.),(1e-3,-5000.)):
        def val(q,k):
            xs=np.array([end,1.,2.][0 if k else 1:]); t=np.column_stack([np.full(len(xs),-np.inf),np.array([end,9.,9.][0 if k else 1:])])
            dt=sp.SurpyvalData(xs,None,None,t,group_and_sort=False); dt.add_covariates(np.array([1.,0,0][0 if k else 1:])[:,None]); return -f.neg_ll(dt,*q)
        q=np.array([*v,b]); w=(np.log(end)+b-v[0])/v[1] if nm=="LogNormal" else np.nan
        print(nm,kind,end,b,"value",float(val(q,1)-val(q,0)),"slope",grad(val)(q,1)-grad(val)(q,0),"| by hand (LogNormal AFT)",np.log(-w)-np.log(v[1]*end) if kind=="AFT" else "",flush=True)

# work spent and answer with and without the limit, same process, alone
import warnings,time,sys; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.univariate.parametric.fitters import windowed_check as w
for nm in sys.argv[2].split(","):
  for n in map(int,sys.argv[1].split(",")):
    r=np.random.default_rng([107,n]); x=r.gamma(2.5,1,n)*3; x=x/(x+8) if nm=='Beta' else x; tl=x*r.uniform(0,.8,n); m=getattr(sp,nm).fit(x,tl=tl)
    from surpyval.univariate.parametric.fitters import windowed_proof as p
    for W in (40_000_000,)+(1e15,)*(nm!='zz'):
        w._WORK=W; t=time.time(); q=w.check_in_windows(m); left=None
        print(nm,n,"%.0e"%W,q.status,"%.0fs"%(time.time()-t),q.why[-75:],flush=True)

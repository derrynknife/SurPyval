"""A start on the level with a real peak d e-folds on the way back."""
import autograd.numpy as np,numpy as onp
from surpyval.univariate.regression._baseline_profile import walk_profile,from_log
def lg(u): return np.where(u<0,u,np.log1p(np.where(u<0,0.,u)))
for d in(2,4,6,8,12):
    out=[]
    for sg in(-1,1):
        def f(x):
            w=sg*lg(x[0])-30.  # 0 where it starts
            return 10.-1e-1*np.exp(-((w+d)/.35)**2)+np.where(w<-d-1,(w+d+1)**2*.1,0.)+.5*x[1]**2
        a=walk_profile(f,onp.array([from_log(sg*30.),0.]),0,(0,)); out.append(None if a is None else (a.kind,None if a.res is None else round(float(a.res.fun),4)))
    print(d,out)

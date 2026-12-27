"""The step in value and slope where the sum takes over from the middle, where a window is narrow."""
import numpy as np,surpyval as sp,time; from autograd import grad
from surpyval.univariate.regression import _likelihood as L; from surpyval.univariate.parametric import _rate_across as R
def one(name,F,v,lo,hi):
    lo,hi=np.array([lo]),np.array([hi]); Z=np.array([[.3]]); f=lambda v:L.model_log_window(F,lo,hi,Z,*[v[i] for i in range(len(v))])[0]; v=np.array(v)
    def at(s): R._SAME_RATE=s; return f(v),grad(f)(v)
    (v1,g1),(v2,g2)=at(1e9),at(-1); R._SAME_RATE=1e-7; print(name,v.tolist(),lo[0],hi[0],"value %.6f step %.2e"%(v2,v1-v2),"slope steps",["%.1e of %.3g"%(a-b,b) for a,b in zip(g1,g2)])
G=sp.PH(sp.Gompertz)
for a,w in ((-1.,1e-3),(-1.,1.5e-3),(-1.,.01),(-3.,1e-4),(-3.,4e-4),(-3.,1e-3)): one("Gompertz",G,[a,1.,.1],20.,20+w)
one("Weibull",sp.PH(sp.Weibull),[1.,.02,.1],1e3,1e3*(1+1e-6)); one("rising, far down",G,[1e-3,1e-14,.1],1.,2.); one("lower tail",sp.PH(sp.Weibull),[1e3,120.,.1],1.,1+1e-9)

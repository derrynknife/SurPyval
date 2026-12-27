import numpy as np,warnings
from autograd import grad
import autograd.numpy as anp
from surpyval.univariate.parametric.fitters import ParameterMap
np.seterr(all="ignore"); warnings.simplefilter("ignore")
f=ParameterMap(0,1).inverse; g=lambda u:(anp.tanh(u/10)+1)/2
u=np.r_[np.linspace(-8000,8000,40001),np.linspace(3550,3560,2001)]
e=lambda a,b:(a==b)|(np.isnan(a)&np.isnan(b))
for k in range(3):
    F,G=np.array([f(v) for v in u]),np.array([g(v) for v in u]); bad=~e(F,G); print("order",k,"differ",bad.sum(),"at |u|",(abs(u[bad]).min(),abs(u[bad]).max()) if bad.any() else "", "old there",G[bad][:3],"new",F[bad][:3],"old nan from",abs(u[np.isnan(G)]).min() if np.isnan(G).any() else None)
    ff,gg=f,g; f=grad(ff); g=grad(gg)

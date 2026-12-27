import warnings; warnings.simplefilter("ignore")
import numpy as np, importlib.util, sys
from scipy.optimize import brentq, minimize_scalar
from surpyval.recurrent import MusaOkumoto as M
s=importlib.util.spec_from_file_location("t",sys.argv[1]); T=importlib.util.module_from_spec(s); s.loader.exec_module(T)
x,i,c=[np.array(v,float) for v in T._LITTLE_GROWTH]; e=c==1; t=78000.
def nll(a,b):
    G=lambda u: np.log1p(a*b*u)/b if b>0 else a*u
    return G(x[e]).sum()-np.sum(np.log(a)-np.log1p(a*b*x[~e]))
def cif(a,b): return np.log1p(a*b*t)/b if b>0 else a*t
m=M.fit(x,i=i,c=c); best=nll(*m.params)
def prof(L): # nll at cif(t)=L, over theta>=0
    f=lambda b: nll(np.expm1(b*L)/(b*t) if b>0 else L/t,b)
    g=[0]+list(np.geomspace(1e-8,3,400)); v=[f(b) for b in g]; k=int(np.argmin(v)); lo,hi=g[max(k-1,0)],g[min(k+1,400)]
    return min(v[k],minimize_scalar(f,bounds=(lo,hi),method="bounded",options=dict(xatol=1e-14)).fun)
h=lambda L:2*(prof(L)-best)-3.841458820694124
L0=cif(*m.params); print("own",brentq(h,L0/4,L0),brentq(h,L0,L0*4),"at dev's 9.62515:",h(9.62515)+3.8415,"at 9.06922:",h(9.0692207)+3.8415)
print(m.cif_cb([t],method="lr"))

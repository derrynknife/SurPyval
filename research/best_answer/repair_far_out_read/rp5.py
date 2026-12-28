import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp; from scipy.optimize import minimize; from surpyval.recurrent import GeneralizedRenewal as GR
src=open("rp1.py").read(); body=src[src.index("    r=np.random"):src.index("    for nm in L:")]
g={"np":np,"s":65}; exec("if 1:\n"+body,g); x,i,c=np.array(g["x"]),np.array(g["i"]),np.array(g["c"]); print(list(zip(i,x.round(4),c)))
m=GR.fit(x,i=i,c=c,dist=sp.LogNormal,kijima="i"); print(m.q,m.model.params,m._neg_ll(np.r_[m.q,m.model.params]),m.maximum,m.maximum_exists)
for q in(.1,1,10,1e3,1e5,1e6,3.037e6,1e7,1e8):
    b=min((minimize(lambda z:m._neg_ll(np.r_[q,z[0],np.exp(z[1])]),[m.model.params[0]+d,l],method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=4000)).fun for d in(0,1e-3) for l in(-6.5,-5.6,-3,-1,0))); print(q,-b)

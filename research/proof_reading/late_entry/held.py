"""Parameters held, on two trees."""
import sys,json,warnings,numpy as np,surpyval as sp
from mine import *
out=[]
import time
for i in range(int(sys.argv[2]),8,2):
  for kd in KINDS:
    x,e,c,n,Z=data(20461232,i,kd); tl=np.where(e>0,e,-np.inf); r=np.random.default_rng(i); Y=np.c_[Z,r.normal(size=x.size)]; p=Y.shape[1]
    for k,f in (("W",sp.WeibullAH),("G",sp.AH(sp.Gompertz))):
        first=f.dist.parameter_names[1 if k=="W" else 0]
        for h,fx in (("last 0",{f"coef_{p-1}":0.}),("all 0",{f"coef_{j}":0. for j in range(p)}),("shape",{first:1.5 if k=="W" else .1/x.max()}),("last .01",{f"coef_{p-1}":.01/x.max()})):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                t0=time.time()
                try: m=f.fit(x,Z=Y,c=c,tl=tl,fixed=fx); out.append([k,kd,i,h,m.maximum,float(m.neg_ll())])
                except Exception as ex: out.append([k,kd,i,h,type(ex).__name__,None,str(ex)[:90]])
                out[-1].append(time.time()-t0)
json.dump(out,open(sys.argv[1],"w"))

"""Fits with late entry: what the ceiling says, against a search of my own over the shapes."""
import sys,time,json,collections,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from mine import *
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C
seed,a,b_=map(int,sys.argv[1:4]); out=[]
for i in range(a,b_):
  for kd in KINDS:
    for nm,kind in (("WeibullAH","W"),("GompertzAH","G")):
        x,e,c,n,Z=D=data(seed,i,kd); tag=[nm,kd,i]
        try: m=(sp.WeibullAH if nm=="WeibullAH" else sp.AH(sp.Gompertz)).fit(x,Z=Z,c=c,tl=np.where(e>0,e,-np.inf),**({"w":n} if kd=="weights" else {}))
        except Exception as ex: out.append([*tag,type(ex).__name__,str(ex)[:90]]); continue
        t=time.time(); f=C.check_shapes(m); t=time.time()-t; last=x.max(); D=(x,e,c,n*len(n)/n.sum() if kd=="weights" else n,Z); r=np.random.default_rng([seed,i,9])
        p=np.asarray(m.params,float); own=ll("W",p[1],p[0]**-p[1],p[2:],D) if kind=="W" else ll("G",p[0],p[1],p[2:],D)
        hi=-np.inf
        s0=p[1] if kind=="W" else p[0]*last
        grid=np.r_[s0,np.geomspace(1e-6,20,14)] if kind=="W" else np.r_[s0,-np.geomspace(.1,30,7),np.geomspace(.1,30,7)]
        if f.gap is not None:
            for s in grid: hi=max(hi,best(kind,s if kind=="W" else s/last,D,1,r)[0])
        out.append([*tag,m.maximum,f.gap,f.reason,f.shape,f.ranges,round(t,2),own,hi,float(m.neg_ll())])
json.dump(out,open(sys.argv[4],"w"))

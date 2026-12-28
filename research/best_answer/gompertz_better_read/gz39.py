import warnings; warnings.simplefilter("ignore")
import sys; sys.argv=["",'9','G','/dev/null','0']
import numpy as np, surpyval as sp; exec(open("gz1.py").read())
x,Z,d,f=data(39); F=sp.AFT(sp.Gompertz); ex=int((d.get("c",np.zeros(len(Z)))==0).sum())
for u in(1.,10.,1e3,1e-3,1e5):
    e={k:(v*u if k in("tl","tr") else v) for k,v in d.items()}; m=F.fit(x*u,Z=Z,**e); print(u,round(m.neg_ll()-ex*np.log(u),6),m.maximum,(np.asarray(m.params)*np.r_[u,u,1,1]).round(6).tolist())

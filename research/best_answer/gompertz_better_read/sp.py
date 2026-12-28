import warnings; warnings.simplefilter("ignore")
import sys; s=int(sys.argv[1]); sys.argv=["",'9','A','/dev/null','0']
import numpy as np, surpyval as sp; exec(open("gz1.py").read())
x,Z,d,f=data(s); o=np.argsort(x); print(np.c_[x,Z,d["c"],d["tl"]][o][-6:]); print(f,len(x))
F=sp.AH(sp.Weibull); m=F.fit(x,Z=Z,fixed=f,**d); xm=x.max(); be=np.asarray(m.params[2:]); print(m.params,m.neg_ll())
D=m.data
for b in(1e2,1e4,1e8,1e16,1e40,1e46,1e60): print(b,float(F.neg_ll(D,xm,b,*be)))

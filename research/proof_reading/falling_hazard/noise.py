"""Pieces, time, memory of ONE window far down the lower tail."""
import sys,time,resource; resource.setrlimit(resource.RLIMIT_AS,(6<<30,6<<30))
import numpy as np,surpyval as sp; from surpyval.univariate.regression import _likelihood as L
try:
    from surpyval.univariate.parametric import _rate_across as R; old=R._pieces; N=[0]
    def w(*a): o=old(*a); N[0]=len(o[0]); return o
    R._pieces=w
except ImportError: N=["-"]
law,kind=sys.argv[1:3]; F=getattr(sp,kind)(getattr(sp,law))
for v in [float(k) for k in sys.argv[3].split(",")]:
    p={"Normal":(v,1.),"Logistic":(v,1.),"Gumbel":(v,1.),"LogNormal":(v,1.),"Weibull":(1e6,v),"LogLogistic":(1e6,v),"Gamma":(v,1.)}[law]
    for lo,hi in ((1.,2.),(1.,1+1e-9)):
        N[0]=0 if N[0]!="-" else "-"; t=time.time()
        try: g=L.model_log_window(F,np.array([lo]),np.array([hi]),np.zeros((1,1)),*p,0.)[0]
        except MemoryError: g="MemoryError"
        dt=time.time()-t
        if g=="MemoryError" or dt>.05 or (N[0]!="-" and N[0]>50): print(law,kind,"parameter",v,"window",(lo,hi),g,"pieces",N[0],round(dt,2),"s",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,"MB",flush=True)
        if dt>25 or g=="MemoryError": sys.exit()
print(law,kind,"to the end")

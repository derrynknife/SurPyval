"""Time and memory at many rows, where the hazard changes in every window."""
import sys,time,resource,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore"); from autograd import grad,value_and_grad
from surpyval.univariate.regression import _likelihood as L
n=int(sys.argv[1]); r=np.random.default_rng(1); lo=r.uniform(50,70,n); hi=lo+r.uniform(1,20,n); Z=r.normal(size=(n,1)); F=sp.PH(sp.Gompertz); p=np.array([-.3,.2,.1]); f=lambda v:L.model_log_window(F,lo,hi,Z,v[0],v[1],v[2]).sum(); t=time.time()
try: v,g=value_and_grad(f)(p); print(n,"value and slope",round(time.time()-t,2),"s, most memory",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,"MB",v)
except MemoryError as e: print(n,"MemoryError",str(e)[:120])

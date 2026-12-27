import sys; sys.argv=["x","none"]; exec(open("./j1b.py").read().split("t0=time.time()")[0])
from surpyval import JointPH, Weibull, ItemLifetime
import surpyval.degradation as dg
P=getattr(sp,"LinearPath",None) or dg.LinearPath
def mk(g): return {float(a):2+.05*a*g.normal()+.3*g.normal() for a in(0.,.5,1.)}
k,K,_,e,Z=items(5,n=36); g=np.random.default_rng(9)
M=[{"m1":mk(g),"m2":mk(g)} for _ in range(36)]
F=JointPH(Weibull,{"m1":P,"m2":P},random_effects="diagonal")
import time; t=time.time()
cmp("two markers two-stage",F,k,K,markers=M,how="two-stage"); print(time.time()-t)
cmp("two markers and modes, joint",F,k,K,markers=M,e=e); print(time.time()-t)

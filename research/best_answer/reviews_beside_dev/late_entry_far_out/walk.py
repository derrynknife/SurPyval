"""walk_profile on objectives whose answer is known: a run to a limit, or a peak so much above the limit, before or after a plateau; with rounding of the size of a far likelihood's."""
import autograd.numpy as np,numpy as onp,collections,sys
from surpyval.univariate.regression._baseline_profile import walk_profile,to_log,from_log
C=collections.Counter(); r=onp.random.default_rng([281226,1])
def lg(u): return np.where(u<0,u,np.log1p(np.where(u<0,0.,u)))
for size in(1.,100.,1e4):
  for rate in(.05,.3,1,2):
    for kind in("limit","peak","second"):
      for h in((0,) if kind=="limit" else (1e-3,1e-6,1e-8,1e-9,1e-10,1e-11,1e-12)):
        for far in(5,20,60):
          for t in range(3):
            c=r.normal(); start=r.uniform(-2,1)
            def f(x):
                w=lg(x[0]); y=x[1]-c*np.tanh(w/10.)
                g=np.exp(-rate*(w+3))
                if kind=="limit": v=g
                elif kind=="peak": v=g-h*np.exp(-((w-far)/3.)**2)      # a peak h above the limit at far
                else: v=g+.5/(1+np.exp((w-far)))-.5                    # a second gain of .5 beyond a plateau
                return size*(1.+1e-0*0)+v+.5*y**2
            try: a=walk_profile(f,onp.array([from_log(start),c*onp.tanh(start/10)]),0,(0,))
            except Exception as e: a=type(e).__name__
            C[kind,h,size,"none" if a is None else a if isinstance(a,str) else a.kind]+=1
[print(*k,v) for k,v in sorted(C.items(),key=str)]

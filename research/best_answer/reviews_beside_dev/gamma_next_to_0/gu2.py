"""Shapes of input and ordinary values, hex, for a comparison."""
import numpy as np,surpyval as sp,warnings,hashlib; warnings.simplefilter("ignore"); G=sp.Gamma; r=np.random.default_rng([281228,21]); h=hashlib.sha256()
for i in range(3000):
    a,b=10**r.uniform(-6,6),10**r.uniform(-100,100); x=r.gamma(max(a,.01),1/b,7)*10**r.uniform(-20,2); x=np.where(x*b<1e-300,1/b,x)
    if i%4==0: x[0]=0.
    if i%9==0: x[1]=np.inf
    for f in("sf","ff","df","hf","Hf","log_sf","log_ff","log_df"): h.update(np.asarray(getattr(G,f)(x,a,b),float).tobytes())
print(h.hexdigest())
def t(l,f):
    try: v=f(); print(l,type(v).__name__,np.shape(v),np.asarray(v).tolist())
    except Exception as e: print(l,type(e).__name__,str(e)[:80])
for f in("sf","ff","Hf","hf","log_sf","log_ff"):
    g=getattr(G,f)
    t(f+" scalar",lambda:g(2.,1.5,.3)); t(f+" int",lambda:g(2,2,1)); t(f+" 0",lambda:g(0.,.5,1.)); t(f+" 0s",lambda:g(np.array([0.,1.]),.5,1.)); t(f+" vec a",lambda:g(1.,np.array([.5,2.]),1.)); t(f+" empty",lambda:g(np.array([]),.5,1.)); t(f+" b0",lambda:g(np.array([1.,2.]),.5,0.)); t(f+" list",lambda:g([1,2],2,1)); t(f+" nan",lambda:g(np.array([np.nan,1.]),.5,1.)); t(f+" grid",lambda:g(np.array([[1.],[2.]]),np.array([.5,2.]),1.)); t(f+" inf",lambda:g(np.array([np.inf,1.]),.5,1.)); t(f+" neg",lambda:g(np.array([-1.,1.]),.5,1.))
    t(f+" N scalar",lambda:g(1e-320,.003,1.)); t(f+" N veca",lambda:g(1e-320,np.array([.003,.5]),1.)); t(f+" N 0",lambda:g(np.array([0.,1e-320,1.]),.003,1.)); t(f+" N grid",lambda:g(np.array([[1e-320],[2.]]),np.array([.003,2.]),1.)); t(f+" N vecb",lambda:g(1e-200,.003,np.array([1e-200,1.]))); t(f+" N a tiny",lambda:g(np.array([1e-320]),1e-320,1.)); t(f+" N a big",lambda:g(np.array([1e-320]),1e6,1.))

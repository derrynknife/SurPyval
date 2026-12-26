import warnings,numpy as np,surpyval as sp
from own import PH,exact
warnings.simplefilter("ignore")
xl=np.array([25.,4,16,18,28,14,8,19]); xr=np.array([25.,4,21,24,38,14,8,19]); c=np.array([1,0,2,2,2,-1,0,0]); e=np.array([-1,1,0,0,0,0,1,1]); n=np.array([2,1,300,1,1,1,1,1]); Z=np.array([[-.1],[1.3],[1],[-1],[.6],[1.2],[.7],[-1]])
m=sp.CoxPH.fit(np.column_stack([xl,xr]),Z,c=c,n=n,e=np.array([None,"b","a","a","a","a","b","b"],dtype=object)); print("package",m.log_likelihood,m.maximum,m.maximum_gap,m.betas.ravel())
for k in m.causes: print(k,m.innermost_intervals(k))
o=PH(xl,xr,c,np.zeros(8),e,n,Z,2); v,p=o.best(np.random.default_rng(0),16); print("any baseline",float(exact(o,p)),p[:2]); kp=np.flatnonzero(o.keep); A=np.unique(np.r_[xl,xr]); print([(f"({A[j//2-1] if j>1 else 0},{A[j//2]})" if j%2==0 and j//2<len(A) else str(A[min(j//2,len(A)-1)]),*np.exp(p[2:]).reshape(2,-1)[:,i].round(5)) for i,j in enumerate(kp)])

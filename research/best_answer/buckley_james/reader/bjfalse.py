"""Buckley-James on this tree: the slopes, rounds and residuals to the bit, and the label.  And, on the branch, what the equations are at the answer."""
import sys,json,hashlib,warnings,numpy as np,surpyval as sp
from surpyval.univariate.regression.buckley_james import buckley_james as B
new=hasattr(B,"_solves")
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,2428]); n=int(r.choice([4,6,10,25,80])); p=int(r.integers(1,min(4,n-2))); Z=r.normal(size=(n,p)) if s%3 else r.integers(0,3,(n,p)).astype(float)
    T=np.exp(Z@r.normal(size=p)+r.normal(size=n)*r.choice([.2,1])); e=r.exponential(np.median(T)*r.choice([1,3]),n)+1e-3; x=np.minimum(T,e); c=(T>e).astype(int); k=np.ones(n)
    if s%5==0: x=np.maximum(np.round(x,1),.1)
    if s%4==0: k=r.integers(1,4,n).astype(float)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.BuckleyJames.fit(x,Z,c=c,n=k.astype(int))
        except Exception as ex: print(json.dumps([s,type(ex).__name__,str(ex)[:60]])); continue
    h=hashlib.sha1(np.concatenate([m.beta,m._resid,m._resid_surv]).tobytes()).hexdigest(); o=[s,h,int(m.n_iter),bool(m.converged),[str(q.message) for q in w]]
    if new and not m.converged and any("back and forth" in str(q.message) for q in w) or (new and not m.converged and m.n_iter<100):
        Y,d,z,ww=m._data; keep=np.isfinite(m.beta); 
        if keep.all():
            g=-m.beta; st=lambda b: B._wls_slope(z,B._impute(Y,d,z@b,ww),ww)-b
            q=np.random.default_rng([s,9]); near=[st(g+1e-5*q.uniform(-1,1,p)) for _ in range(60)]+[st(g)]; A=np.array(near)
            # is 0 in the hull of the values within 1e-5 of the answer, to 3e-5?
            from scipy.optimize import nnls
            M=np.r_[A.T*1e3,1e6*np.ones((1,len(A)))]; b=np.r_[np.zeros(p),1e6]; v,_=nnls(M,b); o+= [float(np.linalg.norm(st(g))),float(np.linalg.norm(A.T@v)),p]
    print(json.dumps(o),flush=True)

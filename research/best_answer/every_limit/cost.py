# corners of {theta: A theta <= c} by trying every choice of p rows; and what one climb costs
import numpy as np, time, itertools
from math import comb
def corners(A,c,p,chunk=200000):
    m=len(A); it=itertools.combinations(range(m),p); out=[]
    while True:
        idx=np.array(list(itertools.islice(it,chunk)))
        if len(idx)==0: break
        M=A[idx]; d=np.linalg.det(M); ok=np.abs(d)>1e-10
        x=np.linalg.solve(M[ok],c[idx][ok][...,None])[...,0]
        f=(x@A.T<=c+1e-9).all(1); out.append(np.round(x[f],9))
    return np.unique(np.concatenate(out),axis=0)
for p in (2,3,4):
    for m in (10,30,100):
        if comb(m,p)>5e6: print('covariates',p-1,'rows',m,'choices',comb(m,p),'not run'); continue
        ts=[];ks=[]
        for s in range(3):
            rng=np.random.default_rng(s); X=np.c_[np.ones(m),rng.normal(size=(m,p-1))]; tr=X@rng.normal(size=p)
            sg=rng.choice([-1.,1.],m)           # alive at s<=t / failed by e>=t, gap small so that a rule exists
            end=tr+sg*rng.exponential(.3,m); A=sg[:,None]*X*1.; c=sg*end
            t0=time.time(); v=corners(A,c,p); ts.append(time.time()-t0); ks.append(len(v))
        print('covariates',p-1,'rows',m,'choices',comb(m,p),'seconds',round(max(ts),3),'corners',ks,flush=True)

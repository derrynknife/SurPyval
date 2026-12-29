"""packageVariance of AalenWeightsTies.lean in numbers beside AalenAdditive with ties"""
import numpy as np, warnings; warnings.simplefilter('ignore'); import surpyval as sp
from surpyval.univariate.regression.additive_hazards import aalen_additive as A
worst=0; more=times=0; bad=[]
for j in range(400):
    r=np.random.default_rng([281229,2,j]); N=int(r.integers(6,30)); p=int(r.integers(1,3)); x=np.ceil(r.uniform(0,N/2.5,N))+1; c=(r.uniform(size=N)<.3).astype(int); c[np.argmin(x)]=0; w=np.exp(r.normal(0,1.2,N)) if j%4 else np.ones(N); Z=r.integers(0,2,(N,p)).astype(float) if j%2 else np.round(r.normal(size=(N,p)),1); tl=np.where(r.uniform(size=N)<.3,np.floor(x*r.uniform(0,.5,N)),0); lam=[0,.5][j%5==0]; P=np.diag(A._penalties(Z,np.ones(N),lam,w)) if lam else np.zeros((p+1,p+1)); X=np.c_[np.ones(N),Z]
    try: M=sp.AalenAdditive.fit(x,Z,c=c,tl=tl,w=w,penalizer=lam)
    except Exception as e: continue
    at={v:q for v,q in zip(np.asarray(M.x),np.asarray(M._B_cov))}; psi=np.zeros((N,p+1)); cnt=np.zeros((p+1,p+1))
    for s in np.unique(x[c==0]):
        R=(tl<s)&(x>=s); G=(X[R].T*w[R])@X[R]+P
        if np.linalg.matrix_rank(G)<p+1: break
        g=np.zeros((N,p+1)); g[R]=w[R][:,None]*np.linalg.solve(G,X[R].T).T; h=np.sum(X*g,1); F=(x==s)&(c==0); far=F&(h>.5+1e-9); fit=X@g[F].sum(0); left=X[R&~F]; T=np.zeros(N,bool)
        for i in np.flatnonzero(F&~far&(fit>.5+1e-9)): T[i]=np.linalg.matrix_rank(np.r_[left,X[[i]]],tol=1e-8)>(np.linalg.matrix_rank(left,tol=1e-8) if len(left) else 0)
        D=far|T; K=F&~D; more+=T.sum(); times+=1; psi+=g*(K-X@g[K].sum(0))[:,None]; cnt+=g[D].T@g[D]; V=psi.T@psi+cnt
        if s in at and np.all(np.isfinite(at[s])):
            d=np.max(np.abs(V-at[s]))/max(np.max(np.abs(V)),1e-300); worst=max(worst,d); 
            if d>1e-8: bad.append((j,s,d))
print(times,'event times,',more,'set aside for ties; largest relative difference',worst,bad[:5],len(bad))

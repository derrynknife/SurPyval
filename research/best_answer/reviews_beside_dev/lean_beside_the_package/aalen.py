"""The definitions of AalenWeightsAlgebra/KaplanMeier/Terms in numbers beside the package's: aalen.py"""
import numpy as np, warnings; warnings.simplefilter('ignore'); import surpyval as sp
from surpyval.univariate.regression.additive_hazards import aalen_additive as A
from surpyval.univariate.nonparametric._weighted import WeightedLadder
worst=np.zeros(4); many=aside=0
for j in range(300):
    r=np.random.default_rng([281229,1,j]); N=int(r.integers(6,30)); p=int(r.integers(0,3)); x=r.permutation(N)+r.uniform(.1,.9,N)+1; c=(r.uniform(size=N)<.3).astype(int); c[np.argmin(x)]=0; w=np.exp(r.normal(0,1.2,N)); tl=np.where(r.uniform(size=N)<.3,x*r.uniform(0,.5,N),-np.inf); Z=r.integers(0,2,(N,p)).astype(float) if j%2 else r.normal(size=(N,p)); lam=[0,.5][j%3==0]; X=np.c_[np.ones(N),Z]; P=np.diag(A._penalties(Z,np.ones(N),lam,w)) if p and lam else np.zeros((p+1,p+1))
    # page: psi kept, counts of those with leverage above 1/2
    psi=np.zeros((N,p+1)); cnt=np.zeros((p+1,p+1)); V=[];T=[]
    for s in np.sort(x[c==0]):
        R=(tl<s)&(x>=s); G=(X[R].T*w[R])@X[R]+P
        if np.linalg.matrix_rank(G)<p+1: break
        g=np.zeros((N,p+1)); g[R]=w[R][:,None]*np.linalg.solve(G,X[R].T).T; h=np.sum(X*g,1); F=(x==s)&(c==0); D=F&(h>.5+1e-9); K=F&~D; e=K-X@g[K].sum(0); psi+=g*e[:,None]; cnt+=g[D].T@g[D]; V.append(psi.T@psi+cnt); T.append(s); aside+=D.sum(); many+=1
    if p and T:
        M=sp.AalenAdditive.fit(x,Z,c=c,tl=np.where(np.isfinite(tl),tl,0),w=w,penalizer=lam); xs=np.asarray(M.x); cov=np.asarray(M._B_cov); at={v:q for v,q in zip(xs,cov)}
        ok=[(v,at[s]) for v,s in zip(V,T) if s in at and np.all(np.isfinite(at[s]))]; worst[3]=max(worst[3],len(T)-len(ok)); a=np.array([o[0] for o in ok]); b=np.array([o[1] for o in ok])
        if len(ok): d=np.max(np.abs(a-b)/np.sqrt(np.einsum('kii,kjj->kij',b,b)+1e-30)*(np.einsum('kii,kjj->kij',b,b)>1e-20)); worst[0]=max(worst[0],d if lam==0 else 0); pen=max(globals().get('pen',0),d if lam else 0)
    L=WeightedLadder(x,c,np.ones(N),np.c_[tl,np.full(N,np.inf)],w)
    for nm,col in(('Kaplan-Meier',1),('Nelson-Aalen',2)):
        inf=np.zeros(N); ct=0; out=[]
        for s in np.sort(x):
            R=(tl<s)&(x>=s); tot=w[R].sum(); F=(x==s)&(c==0)
            if F.any():
                jj=np.flatnonzero(F)[0]; h=w[jj]/tot; last=R.sum()==1
                if last or h>.5+1e-9: ct+=np.inf if last and col==1 else w[jj]**2/(tot*(tot-w[jj])) if col==1 else h*h
                else: inf+=np.where(R,-((np.arange(N)==jj)-h)/((tot-w[jj]) if col==1 else tot),0)
            out.append(np.sum(w**2*inf**2)+ct)
        got=L.log_sf_variance(nm); out=np.array(out); f=np.isfinite(out)&np.isfinite(got); assert np.array_equal(np.isfinite(out),np.isfinite(got))or col==1,(j,nm,out,got); worst[col]=max(worst[col],np.max(np.abs(out[f]-got[f])/(np.abs(got[f])+1e-300)*(got[f]>1e-20),initial=0))
print(many,'event times,',aside,'set aside; Aalen, KM, NA largest relative difference, event times apart',worst,'with a penalty',pen)

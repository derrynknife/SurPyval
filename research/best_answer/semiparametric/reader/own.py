"""The proportional hazards likelihood with a free baseline, written from its definition on cells: each age, and the open gap before it."""
import autograd.numpy as anp, numpy as np
from autograd import value_and_grad
from scipy.optimize import minimize
class PH:
    def __init__(s,xl,xr,c,tl,e,n,Z,K):
        ages=np.unique(np.r_[xl[np.isfinite(xl)],xr[np.isfinite(xr)],tl[np.isfinite(tl)]]); ages=ages[ages>=0]
        # cell 2i: the gap before ages[i]; 2i+1: ages[i]; the last: beyond all
        M=2*len(ages)+1; pos=np.r_[np.arange(len(ages)).repeat(2)*2,0][:0]
        mid=np.empty(M); a0=np.r_[-1.,ages]
        for i,t in enumerate(ages): mid[2*i]=(a0[i]+t)/2; mid[2*i+1]=t
        mid[-1]=ages[-1]+1
        s.n,s.Z,s.K,s.M,s.c=n.astype(float),Z,K,M,c
        N=len(c); ent=np.where(np.isfinite(tl),tl,-1.)
        s.risk=(mid>ent[:,None])
        s.sup=np.zeros((N,M),bool)
        for i in range(N):
            if c[i]==0: s.sup[i]=mid==xl[i]
            elif c[i]==1: s.sup[i]=mid>xl[i]
            elif c[i]==-1: s.sup[i]=(mid<=xr[i])
            else: s.sup[i]=(mid>xl[i])&(mid<=xr[i])
        s.sup&=s.risk; s.e=e; s.run=(c==1)
        s.before=np.array([s.risk[i]&(np.cumsum(s.sup[i])==0) for i in range(N)])
        s.keep=(s.sup&(~s.run[:,None])).any(0)
    def ll(s,p):
        q=s.Z.shape[1]; b=p[:s.K*q].reshape(s.K,q); d=anp.exp(p[s.K*q:].reshape(s.K,-1)); full=[]
        r=anp.exp(anp.dot(s.Z,b.T))                         # N x K
        lam=anp.dot(r,d)                                    # N x cells kept
        rk=s.risk[:,s.keep]; sp=s.sup[:,s.keep]&~s.run[:,None]; bf=s.before[:,s.keep]
        H=anp.concatenate([anp.zeros((lam.shape[0],1)),anp.cumsum(lam*rk,axis=1)[:,:-1]],axis=1)
        out=0.
        surv=-anp.sum(lam*bf,axis=1)
        out=out+anp.sum(s.n*s.run*surv)
        i=np.flatnonzero(~s.run)
        fr=-anp.expm1(-lam)/lam
        share=anp.ones_like(lam) if s.K==1 else None
        if s.K==1: pr=lam*fr
        else:
            pr=0.
            for k in range(s.K):
                own=((s.e==k)|(s.e==-1))[:,None]
                pr=pr+own*(r[:,k:k+1]*d[k][None,:])*fr
        t=anp.sum(anp.where(sp,pr*anp.exp(-H),0.),axis=1)
        return out+anp.sum(s.n[i]*anp.log(t[i]))
    def best(s,rng,starts=4,b0=None):
        q=s.Z.shape[1]; m=int(s.keep.sum()); f=value_and_grad(lambda p:-s.ll(p)); bst=(-np.inf,None)
        for j in range(starts):
            p=np.r_[(b0 if b0 is not None and j%2 else np.zeros(s.K*q))+rng.normal(size=s.K*q)*(.1 if j%2 else 1.5),np.log(1./m)+rng.normal(size=s.K*m)*.7]
            with np.errstate(all="ignore"):
                def g(p):
                    v,h=f(p); return (v,h) if np.isfinite(v) and np.all(np.isfinite(h)) else (1e10,np.zeros_like(p))
                r=minimize(g,p,jac=True,method="L-BFGS-B",bounds=[(-60,60)]*(s.K*q)+[(-45,25)]*(s.K*m),options=dict(maxiter=1500,maxfun=2500,ftol=1e-15,gtol=1e-9))
            if -r.fun>bst[0]: bst=(-r.fun,r.x)
        return bst
import mpmath as mp
mp.mp.dps=50
def exact(s,p):
    """The same in 50 digits."""
    q=s.Z.shape[1]; b=[[mp.mpf(float(v)) for v in r] for r in p[:s.K*q].reshape(s.K,q)]; d=[[mp.exp(mp.mpf(float(v))) for v in r] for r in p[s.K*q:].reshape(s.K,-1)]
    rk=s.risk[:,s.keep]; sp=s.sup[:,s.keep]&~s.run[:,None]; bf=s.before[:,s.keep]; t=mp.mpf(0)
    for i in range(len(s.n)):
        r=[mp.exp(sum(x*mp.mpf(float(z)) for x,z in zip(bk,s.Z[i]))) for bk in b]
        lam=[sum(r[k]*d[k][j] for k in range(s.K)) for j in range(len(d[0]))]
        if s.run[i]: t-=s.n[i]*sum((lam[j] for j in np.flatnonzero(bf[i])),mp.mpf(0)); continue
        H=mp.mpf(0); pr=mp.mpf(0)
        for j in np.flatnonzero(rk[i]):
            if sp[i,j]:
                o=sum(r[k]*d[k][j] for k in range(s.K) if s.e[i] in(k,-1))
                pr+=o/lam[j]*-mp.expm1(-lam[j])*mp.exp(-H)
            H+=lam[j]
        t+=int(s.n[i])*mp.log(pr)
    return t

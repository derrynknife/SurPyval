"""Does the code do what the Turnbull theorems say? Small samples, a search over the masses written apart."""
import sys,warnings;import numpy as np;from collections import Counter
from scipy.optimize import minimize
from surpyval.univariate.nonparametric import _npmle_proof as pr
r=np.random.default_rng(int(sys.argv[1]));C=Counter()
def mats(lo,hi,wl,wh,K):
    a=np.arange(K);return ((lo[:,None]<=a)&(a<=hi[:,None])).astype(float),((wl[:,None]<=a)&(a<=wh[:,None])).astype(float)
def ll(p,A,B,n):
    s,w=A@p,B@p
    return float(n@(np.log(s)-np.log(w))) if s.min()>0 else -np.inf
def free(A,B,n,K,g):
    best=(-np.inf,None)
    for t in range(8):
        def f(th):
            p=np.exp(th-th.max());s,w=A@p,B@p;return -float(n@(np.log(s)-np.log(w))),-(p*(A.T@(n/s)-B.T@(n/w)))
        q=minimize(f,g.normal(size=K)*[1,3,8][t%3],jac=True,method="L-BFGS-B",bounds=[(-60,60)]*K,options=dict(ftol=1e-15,gtol=1e-11,maxiter=2000))
        p=np.exp(q.x-q.x.max());p/=p.sum()
        if -q.fun>best[0]: best=(-q.fun,p)
    return best
def held(A,B,n,K,d,g,x0):
    best=-np.inf
    for t in range(5):
        p0=.7*(x0 if t==0 else g.dirichlet(np.ones(K)))+.3/K
        q=minimize(lambda p:-ll(np.maximum(p,0),A,B,n) if (A@np.maximum(p,0)).min()>0 else 1e6,p0,jac=lambda p:-(A.T@(n/(A@p))-B.T@(n/(B@p))),method="SLSQP",bounds=[(0,1)]*K,constraints=[dict(type="eq",fun=lambda p:p.sum()-1,jac=lambda p:np.ones(K)),dict(type="ineq",fun=lambda p:A@p-d,jac=lambda p:A)],options=dict(ftol=1e-14,maxiter=400))
        p=np.maximum(q.x,0);p/=p.sum()
        if (A@p).min()>=d*(1-1e-6): best=max(best,ll(p,A,B,n))
    return best
warnings.simplefilter("ignore")
for k in range(int(sys.argv[2])):
    K=int(r.integers(2,6));m=int(r.integers(2,8));kind=["left","right","exact","any","mix"][k%5];lo,hi=np.sort(r.integers(0,K,(2,m)),axis=0)
    if kind=="exact": hi=lo.copy()
    wl=np.array([r.integers(0,a+1) for a in lo]);wh=np.array([r.integers(b,K) for b in hi])
    if kind=="left": wh[:]=K-1
    if kind=="right": wl[:]=0
    if kind=="mix":
        t=r.random(m)<.5;wl=np.where(t,0,wl);wh=np.where(t,K-1,wh)
    n=r.integers(1,6,m).astype(float);u=r.random((3,K));g=np.random.default_rng(k)
    A,B=mats(lo,hi,wl,wh,K);ex,why=pr.has_maximum(lo,hi,wl,wh,n,K);C[kind,"exists",ex]+=1
    with np.errstate(all="ignore"): top,pt=free(A,B,n,K,g)
    # a) ceilings, at any masses
    for q in (u[0]/u[0].sum(),u[1]**4/(u[1]**4).sum(),.999*pt+.001*u[2]/u[2].sum(),pt+1e-12):
        q=q/q.sum()
        for mv in(False,True):
            a=pr.prove(lo,hi,wl,wh,n,q,move=mv);C[kind,"gap","none" if a.gap is None else "<=1e-6" if a.gap<=1e-6 else "wide",mv]+=1
            if a.gap is not None and top>ll(a.p,A,B,n)+a.gap+1e-9: print("BELOW A MEMBER",kind,k,top-ll(a.p,A,B,n),a.gap,mv,lo,hi,wl,wh,n,q)
    # b) existence: held off the edge by 1e-4, is anything lost?
    d=1e-4;v=held(A,B,n,K,d,g,pt);lost=top-v
    if ex is True and lost>1e-6: print("EXISTS?",kind,k,lost,lo,hi,wl,wh,n,"S masses",A@pt)
    if ex is False and lost<1e-7: print("NONE?",kind,k,lost,lo,hi,wl,wh,n,"S masses",A@pt)
print({str(a):b for a,b in sorted(C.items(),key=str)})

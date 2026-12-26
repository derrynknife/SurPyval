"""Own values of the Normal ridge (scipy norm, plain numbers) against ceiling, narrow, wide of
normal_ceiling.py. Seed 20261228, fixed before the first run."""
import numpy as np, sys
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar
import normal_ceiling as nc
rng=np.random.default_rng(20261228); INF=np.inf
def lP(p,q,mu,k):   # log chance of (p,q]
    s=np.sqrt(k);a=s*(p-mu);b=s*(q-mu)
    if a>0:a,b=-b,-a
    hi=log_ndtr(b); lo=log_ndtr(a)
    if lo==-INF:return hi
    return hi+np.log(-np.expm1(lo-hi)) if lo<hi else -INF
def ll(R,mu,k):
    v=0
    for a,e,l,r,n in zip(*R):
        t=(.5*np.log(k/(2*np.pi))-k*(a-mu)**2/2) if a==e else lP(a,e,mu,k)
        v+=n*(t-lP(l,r,mu,k))
    return v if np.isfinite(v) else -1e300
def ridge(R,k):
    # concave in eta=mu k -> unimodal in mu
    sd=1/np.sqrt(k); g=np.r_[np.linspace(-1-8*sd,2+8*sd,121),-np.geomspace(1,1e3,30)*sd*8,np.geomspace(1,1e3,30)*sd*8];g.sort()
    y=[ll(R,m,k) for m in g];j=int(np.argmax(y))
    o=minimize_scalar(lambda m:-ll(R,m,k),bounds=(g[max(j-1,0)],g[min(j+1,len(g)-1)]),method='bounded',options=dict(xatol=1e-10*sd))
    return max(y[j],-o.fun)
def sample():
    m=rng.integers(2,8);o=[]
    for _ in range(m):
        l,a,e,r=np.sort(rng.uniform(0,1,4)); u=rng.random(5)
        if u[0]<.5:l=-INF
        if u[1]<.5:r=INF
        if u[2]<.35:e=a
        elif u[2]<.55:a=l
        elif u[2]<.75:e=r
        if a==l and e==r: e=a=rng.uniform(max(l,0),min(r,1))
        o.append((a,e,l,r,float(rng.integers(1,5))))
    return tuple(map(np.array,zip(*o)))
low={'ceiling':0,'narrow':0,'wide':0};cnt=dict(low);gap=[];proved=0;wrong=0
for i in range(60):
    R=sample(); Q=nc.Rows(*R); 
    tr=lambda v:(v-Q.low)/Q.scale
    S=(tr(R[0]),tr(R[1]),tr(R[2]),tr(R[3]),R[4])
    shift=0.
    # same density constant: compare own likelihood on scaled ages
    # package value at a point against own
    ks=np.exp(rng.uniform(np.log(1e-2),np.log(300),4))
    for k in ks:
        eta=Q.ridge(np.array([k]))[0]; 
        if abs(eta/k)<1e3:
            d=abs(Q.values(np.array([k]),np.array([eta]))[0][0]-ll(S,eta/k,k)); 
            if ll(S,eta/k,k)>-1e200 and d>1e-6*(1+abs(ll(S,eta/k,k))): print('value differs',i,k,d,eta/k)
        w=np.exp(rng.uniform(-5,-.5));u,v=k,k*(1+w)
        U=Q.ceiling(np.array([u]),np.array([v]))[0]
        if np.isfinite(U):
            top=max(ridge(S,t) for t in np.linspace(u,v,5)); cnt['ceiling']+=1; low['ceiling']+=U<top-1e-7*(1+abs(top)); gap.append(U-top)
    for k in (.03,.3,3.):
        U=Q.wide(k)
        if np.isfinite(U):
            top=max(ridge(S,t) for t in k*np.array([1,.5,.1,.01,1e-3])); cnt['wide']+=1; low['wide']+=U<top-1e-7*(1+abs(top))
    for k in (30.,300.,3e3,3e4):
        U=Q.narrow(k)
        if np.isfinite(U):
            top=max(ridge(S,t) for t in k*np.array([1,1.5,3,10,100])); cnt['narrow']+=1
            if U<top-1e-7*(1+abs(top)): low['narrow']+=1; print('narrow',i,k,U,top)
print('own best above the bound:',low,'of',cnt,'median gap',np.median(gap))

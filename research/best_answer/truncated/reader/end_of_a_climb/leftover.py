"""Each bound by itself, at the points _top accepts, for flat Weibull with
ranges and for shut/open windows: how large lam*max sqrt(x'B^-1 x)*c is (the
condition of the lemma), and the bound on the slope's error relative to its
terms.  python leftover.py KIND FIRST LAST"""
import sys,numpy as np
import surpyval.utils.windowed_maximum_proof as W
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); INF=np.inf
kind=sys.argv[1]; A=[];none=0
for seed in range(int(sys.argv[2]),int(sys.argv[3])):
    rng=np.random.default_rng([seed,75]); G=int(rng.integers(3,6)); m=int(rng.choice([2,4,30])); apart=2.**-rng.integers(3,24)
    base=np.round(rng.normal(size=(G,G)),1); base[:,0]=1; X=base.copy(); X[1]=X[0]+apart*np.r_[0,np.round(rng.normal(size=G-1),1)]
    g=np.repeat(np.arange(G),m); N=g.size; n=np.round(10**rng.uniform(0,rng.choice([.1,2,5]),N))
    s=np.round(rng.random(N)**rng.choice([1,3]),3)+.005; s/=s.max(); l=np.round(s*rng.random(N),3)*.95
    if np.any(s<=l): continue
    kindof=rng.integers(0,3,N); e=np.where(kindof==0,s,np.where(kindof==1,INF,np.minimum(1,s+10**rng.uniform(-3,-.1,N)))); r=np.full(N,INF)
    if kind=="window": e=s.copy(); r=np.round(s+rng.random(N)*(1-s),3)+.002; r[rng.random(N)<.1]=INF
    S=Seen(s,e,l,r,X[g],n,1e-10,0.); keep=[]
    o=W._top
    def spy(f,k):
        t=o(f,k); keep.append((f,t)); return t
    W._top=spy
    try: (W._flat_cloglog if kind=="cloglog" else W._ended)(S)
    finally: W._top=o
    if not keep or keep[-1][1] is None: none+=1; continue
    f,k=keep[-1]; v,sl,H=f(k); B=-H; lam=np.sqrt(max(float(sl@np.linalg.solve(B,sl)),0)); allowed=np.sqrt(1e-17*(1+abs(v)))
    x=S.X; lev=np.sqrt(np.einsum("ij,ji->i",x,np.linalg.solve(B,x.T))); eta=x@k; w=S.watched
    if kind=="cloglog":
        rr=np.exp(eta); rg=np.isfinite(e)&(e>s); xx=np.where(rg,rr*S.width,0); c=np.maximum(1,xx)
        q=np.where(rg,W._share(xx),0); bend=np.where(rg,q*(xx+q-1),0)+w*rr
        mid=(s+l)/2; mid2=np.where(rg,(e+s)/2,0); d2=np.sum(n*(w*rr*mid-0)**2/np.where(bend>0,bend,1)) if 0 else np.sum(n*np.where(bend>0,(w*rr*mid+np.where(rg,q*(xx+q-1),0)*mid2)**2/np.where(bend>0,bend,1),0))
        size=np.sum(n*(np.where(e==s,s,0)+rr*w*mid+q*mid2))
    else:
        _,_,sq,var=W._tilted(S,eta); op=~np.isfinite(r); c=np.where(op,2/np.abs(eta),r-l)
        d2=np.sum(n*np.where(op,var*(l+2/np.abs(np.where(op,eta,1)))**2,var*np.where(op,1,r)**2)); size=.5*np.sum(n*(sq+s*s))
    A.append((np.max(allowed*c*lev),2*allowed*np.sqrt(d2)/size,np.max(lam*c*lev),2*lam*np.sqrt(d2)/size,seed))
A=np.array(A); print(kind,len(A),"none",none)
for j,t in enumerate(("condition, promise as allowed","slope share, as allowed","condition, promise as found","slope share, as found")): print("  %-32s max %.2g  over .5: %d  over 1e-8: %d  over 1e-6: %d"%(t,A[:,j].max(),(A[:,j]>.5).sum(),(A[:,j]>1e-8).sum(),(A[:,j]>1e-6).sum()))

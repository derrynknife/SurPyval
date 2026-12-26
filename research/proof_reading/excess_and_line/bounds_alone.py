import sys,time,numpy as np,warnings; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from types import SimpleNamespace as NS
from surpyval.univariate.relative import _excess_proof as E
from surpyval.univariate.regression.additive_hazards import _peak as K
rng=np.random.default_rng(20261230); t0=time.time(); st={}
def note(n,d):
    d=d[~np.isnan(d)]; a=st.setdefault(n,[0,0,-np.inf]); a[0]+=d.size; a[1]+=int((d>1e-9).sum()); a[2]=max(a[2],d.max(initial=-np.inf))
def prob():
    n=int(rng.integers(3,12)); K_=int(rng.integers(1,4)); x=rng.exponential(5,n)+.1; cuts=np.sort(rng.uniform(.1,.95,K_-1))*x.max(); ed=np.r_[0,cuts,np.inf]
    D=np.maximum(np.clip(x[:,None],ed[:-1],ed[1:])-ed[:-1],0); k=np.searchsorted(cuts,x,'left'); ev=(rng.random(n)<.7)*1.; w=rng.integers(1,4,n)*1.
    z=rng.choice([0,1,2,3.],n) if rng.random()<.6 else rng.normal(size=n)
    if np.ptp(z)==0: return prob()
    z=(z-z.mean())/z.std(); return NS(n=w,event=ev,D=D,k=k,K=K_,Zs=z[:,None],Z=z[:,None],lam_P=np.where(ev>0,10.**rng.uniform(-3,.5,n),0),H_P=np.zeros(n),at_risk=w@D)
def P(p,b):  # highest over rates, by a fine search from the slope's sign (bisection)
    out=np.zeros(b.size); r=np.exp(np.outer(b,p.Zs[:,0]))
    for k in range(p.K):
        e=(p.event>0)&(p.k==k); T=r@(p.n*p.D[:,k])
        if not e.any(): continue
        a,l,n=r[:,e],p.lam_P[e],p.n[e]; lo=np.full(b.size,-300.); hi=np.log(n.sum()/T)+1e-9
        for _ in range(80):
            m=.5*(lo+hi); up=(a/(l+np.exp(m)[:,None]*a))@n>T; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
        u=np.exp(lo); out+=np.log(l+u[:,None]*a)@n-u*T
    return out
def law(nm,z): return K._LAWS[nm].terms(z)
while time.time()-t0<55:
    p=prob(); f=E.OneCovariate(p); mid=rng.uniform(-5,5,20); half=10.**rng.uniform(-4,.7,20); top=f.over(mid,half)
    for q in (-1,-.5,.3,1): note("E6 over",P(p,mid+q*half)-top)
    for way in (-1.,1.):
        B=way*rng.uniform(.5,8); note("past",P(p,B*(1+rng.exponential(size=20)))-f.past(B))
        L=f.limit(way)
        if np.isfinite(L.top): 
            far=P(p,np.array([way*50./np.diff(np.unique(p.Zs)).min()])); note("limit least",np.where(np.isfinite(far)&(50./np.diff(np.unique(p.Zs)).min()<150),np.maximum(L.least-far,far-L.top)-1e-7,np.nan)) if np.ptp(p.Zs)>0 else 0
        if L.end is not None: note("limit end",P(p,way*(L.end+rng.exponential(size=20)))-L.top)
    q=E.elsewhere
    nm=list(K._LAWS)[rng.integers(6)]; n=int(rng.integers(3,10)); x=rng.exponential(3,n)+.05; fl=rng.random(n)<.7; fl[0]=True; w=rng.integers(1,4,n)*1.; m=int(rng.integers(1,3)); Z=rng.integers(0,3,(n,m))*1.; Z+=(rng.random()<.3)*rng.normal(size=(n,m))
    if np.linalg.matrix_rank(Z)<m or np.linalg.matrix_rank(Z[fl])<m or np.any(np.abs(Z).max(0)==0): continue
    d=K.Data(K._LAWS[nm],x,fl,w,Z)
    def ell(a,s,be):
        z=a[:,None]+s[:,None]*d.y; lh,_,H,_=d.law.terms(z); h=np.exp(lh[:,fl]+np.log(s)[:,None]+d.log_J)+be@d.Z.T
        return np.where((h>0).all(1),np.log(np.where(h>0,h,1))@d.nf-H@d.n-be@d.T,-np.inf)
    M=12; mid=np.column_stack([rng.normal(0,3,M),10.**rng.uniform(-1,1.3,M)]); half=np.column_stack([10.**rng.uniform(-3,.5,M),mid[:,1]*10.**rng.uniform(-3,-.05,M)])
    top,D,_=d.over(mid,half); on,Do,_=d.over(mid,np.column_stack([0*half[:,0],half[:,1]]),onwards=True)
    for q in range(6):
        ua,us=rng.uniform(-1,1,(2,M)); ua,us=(np.sign(ua),np.sign(us)) if q<3 else (ua,us); a,s=mid[:,0]+ua*half[:,0],mid[:,1]+us*half[:,1]
        z=a[:,None]+s[:,None]*d.y; u=np.exp(d.law.terms(z)[0][:,fl]+np.log(s)[:,None]+d.log_J); b=d.dual(u).beta
        note("A7 box",ell(a,s,b)-top); a2=mid[:,0]+rng.exponential(3,M); u=np.exp(d.law.terms(a2[:,None]+s[:,None]*d.y)[0][:,fl]+np.log(s)[:,None]+d.log_J); note("A8 upwards",ell(a2,s,d.dual(u).beta)-on)
    j=0; lo_,hi_=mid[j,1]-half[j,1],mid[j,1]+half[j,1]; b_=d.below(mid[j,0],lo_,hi_); s=rng.uniform(lo_,hi_,20); a=mid[j,0]-rng.exponential(2,20)
    u=np.exp(d.law.terms(a[:,None]+s[:,None]*d.y)[0][:,fl]+np.log(s)[:,None]+d.log_J); note("A8 downwards",ell(a,s,d.dual(np.maximum(u,1e-139)).beta)-b_)
for k,v in st.items(): print(k,"members",v[0],"above",v[1],"worst %.2g"%v[2])

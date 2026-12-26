"""Theorems 29 to 31 in code: each ceiling by itself in fractions-like precision, the whole search against other
starts, and 'has a best answer' against data that have none. With the ends of the boxes mutated, to see the check bite."""
import sys, collections, itertools, numpy as np, mpmath as mp
from surpyval.univariate.nonparametric import _npmle_proof as pr, _window_ceiling as W
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence
mp.mp.dps=40; rng=np.random.default_rng([31,int(sys.argv[1])]); seen=collections.Counter(); worst=collections.defaultdict(lambda:-np.inf)
def block(weights):
    while True:
        K,m=int(rng.integers(3,8)),int(rng.integers(3,10)); wl,lo,hi,wh=np.sort(rng.integers(0,K,(m,4)),axis=1).T
        n=rng.integers(1,30,m).astype(float) if not weights else np.exp(rng.normal(0,2,m))
        r,_=pr.simplify(pr.Rows(lo,hi,wl,wh,n,K))
        if not len(r.n): continue
        b=pr.blocks(r)
        if len(b.start)==1 and not (b.left[0] or b.right[0] or b.exact[0]) : return r
def val(q,p):
    P=[mp.mpf(float(v)) for v in p]; t=sum(P); f=lambda M: [sum(a for a,k in zip(P,row) if k)/t for row in M]
    s,v=f(q.S),f(q.V)
    if min(s)<=0 or min(v)<=0: return mp.mpf("-inf")
    return sum(mp.mpf(float(n))*mp.log(a) for n,a in zip(q.n,s))-sum(mp.mpf(float(n))*mp.log(a) for n,a in zip(q.N,v))
def draw(K): 
    p=rng.dirichlet(np.full(K,rng.choice([.1,.5,1.]))); p[rng.random(K)<.2]*=10.**-rng.integers(1,14); return p/p.sum()
for _ in range(int(sys.argv[2])):
    r=block(rng.random()<.3); q=W.Windows(r); K=q.K; d=len(q.N)
    if d>6: continue
    for _ in range(3):
        p=draw(K); w=q.V@p; wide=rng.uniform(.01,2,d); l=np.where(rng.random(d)<.3,0,w*np.exp(-wide)); u=np.minimum(w*np.exp(wide*rng.random(d)),1.)
        if rng.random()<.3: j=rng.integers(d); u[j]=w[j]*(1+1e-13)
        if rng.random()<.3: j=rng.integers(d); l[j]=w[j]*(1-1e-13)
        if not np.all(l<u): continue
        v=val(q,p)
        if not mp.isfinite(v): continue
        near=draw(K) if rng.random()<.5 else p; high=q.ceiling(l,u,near,-np.inf)[0]; worst["29"]=max(worst["29"],float(v-mp.mpf(high)))
        bad=q.ceiling(l,u*np.where(np.arange(d)==0,.8,1) if u[0]*.8>l[0] else u,near,-np.inf)[0]; seen["29 mutated: caught"]+=float(v-mp.mpf(bad))>1e-12
    p=q.settled(q.climb(draw(K),20000)); fl=q.value(p); w=q.V@p
    if np.isfinite(fl):
        for half in (.5,.2,.05,.01):
            l,u=w*np.exp(-half),np.minimum(w*np.exp(half),1); up=q.rise(l,u,p,fl)
            if up is None: continue
            seen["30 settled"]+=1; b=val(q,p)
            for _ in range(25):
                z=p+rng.random()**rng.integers(1,8)*(draw(K)-p); a=q.V@z
                if np.all((l<=a)&(a<=u)): worst["30"]=max(worst["30"],float(val(q,z)-b-mp.mpf(up)))
            break
    f=W.window_ceiling(r,np.full(K,1/K),200); no=npmle_existence(*r)[0]; seen["search",no,"top" if f.top is not None else "-","exists" if f.exists else "-"]+=1
    if f.top is not None:
        for _ in range(5):
            z=q.climb(draw(K),4000); worst["31"]=max(worst["31"],float(val(q,z)-mp.mpf(f.top)))
    if no=="does not exist" and f.exists: print("FALSE exists",r)
print(dict(worst)); [print(v,k) for k,v in sorted(seen.items(),key=str)]

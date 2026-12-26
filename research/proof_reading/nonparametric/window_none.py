"""Only data known to have no best answer: 'has one' must never be said, whatever the start and the budget."""
import sys, collections, numpy as np
from surpyval.univariate.nonparametric import _npmle_proof as pr, _window_ceiling as W
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence
rng=np.random.default_rng([32,int(sys.argv[1])]); c=collections.Counter()
while sum(c.values())<int(sys.argv[2]):
    K,m=int(rng.integers(3,7)),int(rng.integers(3,8)); wl,lo,hi,wh=np.sort(rng.integers(0,K,(m,4)),axis=1).T
    n=np.exp(rng.normal(0,3,m)) if rng.random()<.5 else rng.integers(1,1000,m).astype(float); r=pr.Rows(lo,hi,wl,wh,n,K)
    if npmle_existence(*r)[0]!="does not exist": continue
    r2,_=pr.simplify(r)
    if not len(r2.n): continue
    b=pr.blocks(r2)
    if len(b.start)!=1 or npmle_existence(*r2)[0]!="does not exist": continue
    f=W.window_ceiling(r2,rng.dirichlet(np.ones(r2.K)),int(rng.choice([1,20,60]))); c[f.exists,f.top is not None]+=1
    if f.exists: print("FALSE",r2,f,flush=True)
print(dict(c))

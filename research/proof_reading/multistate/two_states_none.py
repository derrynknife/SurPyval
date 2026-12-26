"""has_maximum of two states at gaps of several lengths against the limit B. Seeds fixed."""
import sys, numpy as np, collections
from scipy.optimize import minimize
from surpyval.multistate import _two_way_proof as T
rng=np.random.default_rng(int(sys.argv[1])); seen=collections.Counter()
def G(w):
    N2=w.seen[:,[1,3]].sum(); N=w.seen.sum(); q=N2/N; return sum(k*np.log(v) for k,v in ((N2,q),(N-N2,1-q)) if k)
for _ in range(int(sys.argv[2])):
    k=int(rng.integers(1,4)); t=np.sort(rng.choice([1.,2,3,5,8,1.5],k,replace=False)); s=rng.integers(0,int(rng.choice([2,4,9,30])),(k,4)).astype(float)
    if not (s.sum(1)>0).all(): continue
    w=T.TwoWay(t,s); e=T.has_maximum(w); B=G(w); best=T.highest_seen(w)[0]
    for v0 in rng.uniform(-3,3,(6,2)):
        r=minimize(lambda v:-w.log_likelihood(*np.exp(np.clip(v,-30,30))),v0,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-13,maxiter=2000)); best=max(best,-r.fun)
    if w.moves.sum()==0: best=0.
    if e is False: seen["none, and "+("nothing reaches the limit" if best<B-1e-13 or True and best<=B+1e-10 else "FALSE")]+=1
    elif e: seen["one, and "+("the limit is passed or reached" if best>=B-1e-9 else "not seen: "+str((t,s.tolist(),best-B)))]+=1
    else: seen["not known, best - B "+("above" if best>B+1e-9 else "not above")]+=1
for q in sorted(seen.items()): print(q)

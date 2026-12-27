"""A rule by rank (the failures tell all other columns apart), _only_way_off and, an enumeration of the cone's edges in whole numbers:
small lives with one to three covariates. Seed 5 fixed."""
import itertools,time,collections,numpy as np
from fractions import Fraction
import sympy as sy
from surpyval.degradation._bounds import _only_way_off
r=np.random.default_rng(5); n=collections.Counter(); t=0
def truth(j,Z,c):
    A=sy.Matrix([[1,*map(int,z)] for z in Z]); F=[i for i in range(len(c)) if c[i]==0]
    N=A.extract(F,range(A.cols)).nullspace(); d=len(N)
    if not d: return False
    B=sy.Matrix.hstack(*N); G=[(A.row(i)*B)*(-1 if c[i]==1 else 1) for i in range(len(c)) if c[i]]
    ok=lambda v: all((g*v)[0]<=0 for g in G)
    c0=[]; 
    if d==1: c0=[sy.Matrix([1]),sy.Matrix([-1])]
    else:
        rows=[g for g in G if any(g)]+[sy.Matrix([[int(a==b) for b in range(d)]]) for a in range(d)]
        for S in itertools.combinations(rows,d-1):
            K=sy.Matrix.vstack(*S).nullspace()
            for k in K: c0+=[k,-k]
        c0+=[a+b for a,b in itertools.combinations([v for v in c0 if ok(v)][:12],2)]
    ways=[B*v for v in c0 if ok(v) and any(v)]
    e=lambda w: all(w[k]==0 for k in range(len(w)) if k!=j+1)
    return any(e(w) for w in ways) and all(e(w) for w in ways)
for _ in range(1500):
    p=int(r.integers(1,4)); m=int(r.integers(4,11)); c=r.choice([0,1,1,-1] if r.random()<.4 else [0,1],m); Z=r.integers(-1,3,(m,p))
    if r.random()<.8: Z[c==0,0]=0
    if r.random()<.5 : Z[c!=0,0]=np.abs(Z[c!=0,0])
    if p>1 and r.random()<.5: Z[c==0,1]=Z[c==0,1][0] if (c==0).any() else 0
    if not (c==0).any() or not (c!=0).any() or np.any(Z[c==0,0]!=0): continue
    shift=r.integers(-1,2,p)*(r.random()<.3); shift[0]=0   # (a centre: the failures stay at 0 in the first)
    code=_only_way_off(0,Z+shift,c); want=truth(0,Z.tolist(),c.tolist()); O=np.column_stack([np.ones(m),Z[:,1:]])[c==0]
    rank=bool(np.linalg.matrix_rank(O)==O.shape[1]); off=(Z[:,0]!=0)&(c!=0); side=np.sign(np.where(c==1,1,-1)*Z[:,0])[off]
    tell="no unit moves" if not off.any() else "sides against each other" if len(set(side))>1 else "one side"
    n["rank %s, code %s, true %s, %s"%(rank,code,want,tell)]+=1
    if code!=want and off.any() or (rank and not code and tell=="one side"): print("DIFFERS",Z.tolist(),c.tolist())
    if code and not rank and n["shown"]<4: n["shown"]+=1; print("only the programme",Z.tolist(),c.tolist())
for k,v in sorted(n.items()): print(v,k)

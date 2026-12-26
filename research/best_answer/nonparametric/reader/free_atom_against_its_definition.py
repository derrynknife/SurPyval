# Data against the statement: _free_atom_certificate names an atom exactly when the statement's two conditions hold by their definitions
import numpy as np
from surpyval.univariate.nonparametric._turnbull_npmle import _free_atom_certificate as cert
rng=np.random.default_rng(20261226); wrong=0; named=0; rises=0
for t in range(40000):
    K=int(rng.integers(2,8)); m=int(rng.integers(1,6)); e=np.sort(rng.integers(0,K,(m,4)),axis=1)
    wl,lo,hi,wh=e.T
    at=cert(lo,hi,wl,wh,K)
    S=[set(range(a,b+1)) for a,b in zip(lo,hi)]; W=[set(range(a,b+1)) for a,b in zip(wl,wh)]
    good=[a for a in range(K) if all(a in s for s,w in zip(S,W) if a in w) and any(a in S[i] and any(S[j]<=W[i]-S[i] for j in range(m)) for i in range(m))]
    wrong+= (at>=0)!=bool(good) or (at>=0 and at not in good)
    if at>=0:
        named+=1; p=rng.dirichlet(np.ones(K))*(rng.random(K)<.7)+0.
        f=lambda q:sum(np.log(q[list(s)].sum()/q[list(w)].sum()) for s,w in zip(S,W))
        if all(p[list(s)].sum()>0 for s in S):
            q=p.copy(); q[at]+=.1; rises+= f(q)<=f(p)
print("differ from the definition:",wrong,"named:",named,"did not rise:",rises)

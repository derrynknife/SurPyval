# is the best limit reached on the ways whose equalities cannot be added to?
from below import *; from collections import Counter
C=Counter(); import time; T0=time.time(); j=0
while time.time()-T0<270:
    j+=1; D=draw(sd:=int(sys.argv[1]),j)
    if len({d[0][1] for d in D})<2: continue
    if rule(D) and any(d[2]==d[3] for d in D): continue
    rng=np.random.default_rng(j); L=limits(D,rng,5)
    for kind in ('rare','flat'):
        W=[(frozenset(i for i,q in enumerate(a[1]) if q==0),a[2]) for a in L if a[0]==kind]
        if not W: continue
        al=max(w[1] for w in W); mx=max(w[1] for w in W if not any(w[0]<v[0] for v in W))
        C[kind,'same' if mx>al-1e-5 else 'LESS']+=1
        C[kind,'ways',]+=len(W); C[kind,'corners']+=sum(not any(w[0]<v[0] for v in W) for w in W)
        if mx<=al-1e-5: print(j,kind,mx,al)
    if rule(D):
        W=[(len(T),best(lambda t:steep_val(T,t),[rng.normal(0,2,2) for _ in range(5)])[0] if T else 0.,frozenset((x[1],d,n) for x,n,d in T)) for T,kp in steep(D)]
        W=[(tuple(sorted(map(str,w[2]))),w[1],w[2]) for w in W]
        al=max(w[1] for w in W); mx=max(w[1] for w in W if not any(w[2]<v[2] for v in W)); C['steep','same' if mx>al-1e-5 else 'LESS']+=1
print(C)

# Lemma 21 for the logistic tail ways and steep ways (both laws)
from nl import *; import nl, time
from below_six import draw
def patt(D,al):
    return patterns(D,al)
C=Counter(); T0=time.time(); j=0
while time.time()-T0<float(sys.argv[2]):
    j+=1; D=draw(int(sys.argv[1]),j)
    if len({d[0][1] for d in D})<2 or (rule(D) and any(d[2]==d[3] for d in D)): continue
    rng=np.random.default_rng(j); L=[a for a in limits('l',D,rng,6) if a[0]=='tail']
    if not L: continue
    F=[frozenset(i for i,q in enumerate(a[1]) if q==0) for a in L]; cor=[a for a,f in zip(L,F) if not any(f<g for g in F)]
    al=max(a[2] for a in L); mx=max(a[2] for a in cor); C['ways']+=len(L); C['corners']+=len(cor); C['same' if mx>al-1e-5 else 'LESS']+=1
    if mx<=al-1e-5: print(j,mx,al,flush=True)
print(C)

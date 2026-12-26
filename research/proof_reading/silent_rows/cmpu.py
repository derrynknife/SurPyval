import json,sys,collections
a,b=(json.load(open(f)) for f in sys.argv[1:3]); C=collections.Counter(); ex={}
assert len(a)==len(b); print(len(a), collections.Counter(r[3] for r in b))
for p,q in zip(a,b):
    if p[4] is None or q[4] is None: k=("refusal",p[3],q[3]) if p[3]!=q[3] or p[6]!=q[6] else None
    else:
        d=q[4]-p[4]; k=("LOWER ll" if d>1e-5 else "higher ll" if d<-1e-5 else "same ll",p[3],q[3],"warn+" if set(q[6])-set(p[6]) else "", "warn-" if set(p[6])-set(q[6]) else "")
        if k==("same ll",p[3],p[3],"",""): k=None
    if k: C[k]+=1; ex.setdefault(k,[]).append((p,q))
for k,v in C.most_common(): print(v,k); [print("     ",x) for e in ex[k][:2] for x in e]

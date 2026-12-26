import json,collections,numpy as np,glob,sys
pre=sys.argv[1] if len(sys.argv)>1 else "q"
g=lambda t:sum((json.load(open(f)) for f in sorted(glob.glob(f"{pre}_{t}_*.json"))),[])
A,B=g("dev"),g("l2"); C=collections.Counter(); X=collections.defaultdict(list); print(len(A),len(B))
for p,q in zip(A,B):
    assert p[:4]==q[:4]
    if p[5] is None or q[5] is None: k=("refusal",p[4],q[4]) if (p[4],p[6])!=(q[4],q[6]) else None
    else:
        d=q[5]-p[5]; k=(p[3],"LOWER" if d>1e-6 else "higher" if d<-1e-6 else "same",p[4],q[4],"w+" if set(q[7])-set(p[7]) else "","w-" if set(p[7])-set(q[7]) else "")
        if k[1]=="same" and p[4]==q[4] and not k[4] and not k[5]: k=None
    if k: C[k]+=1; X[k].append((p,q))
print(collections.Counter(q[4] for q in B)); print("time dev",sum(p[8] for p in A),"new",sum(q[8] for q in B),"tl only",sum(p[8] for p in A if p[3]=="tl"),sum(q[8] for q in B if q[3]=="tl"))
for k,v in C.most_common(): print(v,k); [print("    ",r[:8]) for e in X[k][:int(sys.argv[2]) if len(sys.argv)>2 else 3] for r in e]

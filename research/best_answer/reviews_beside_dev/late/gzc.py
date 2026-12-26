import json,collections,glob
def L(w): 
    d=collections.defaultdict(dict)
    for f in glob.glob(f"gz_{w}_?.jsonl"):
        for r in map(json.loads,open(f)): d[r[0],r[1]][r[2]]=r[3:]
    return d
A,B=L("sm"),L("gz"); T=collections.defaultdict(lambda:[0]*8)
for k in B:
    if k not in A: continue
    v=[q[0] for d in (A[k],B[k]) for q in d.values() if q[0] is not None]
    if not v: T[k[1]][6]+=1; continue
    top=max(v)
    for u in B[k]:
        if u not in A[k]: continue
        a,b=A[k][u],B[k][u]; t=T[k[1]]; t[0]+=1
        t[1]+=a[0] is None or a[0]<top-1e-5; t[2]+=b[0] is None or b[0]<top-1e-5; t[3]+=a[1]=="unverified"; t[4]+=b[1]=="unverified"
        if a[0] is not None and (b[0] is None or b[0]<a[0]-1e-6): t[5]+=1; print("WORSE",k,u,a,b)
        if u==1.0 and a[:2]!=b[:2]: print("unit 1 differs",k,a,b)
print("model: fits | below the best: dev, branch | unverified: dev, branch | worse | all refused")
for k,t in T.items(): print(f"{k:18s}",t[:7])
print("time",sum(q[2] for d in A.values() for q in d.values()),sum(q[2] for k,d in B.items() for q in d.values()))

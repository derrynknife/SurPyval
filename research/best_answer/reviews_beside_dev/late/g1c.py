import json,collections
L=lambda w:{tuple(r[:3]):r[3:] for i in range(4) for r in map(json.loads,open(f"g1_{w}_{i}.jsonl"))}
A,B=L("sm"),L("gz"); T=collections.defaultdict(collections.Counter); top=collections.defaultdict(lambda:-1e99); print(len(A),len(B))
for d in (A,B):
    for k,v in d.items():
        if v[0] is not None: top[k[:2]]=max(top[k[:2]],v[0])
for k,b in B.items():
    if k not in A: continue
    a=A[k]; t=T[k[1]]; ml=k[1] not in("MPS","MSE") and "pen" not in k[1]
    t["n"]+=1
    if a[0] is None or b[0] is None: t["REF same" if a[1]==b[1] else "REF DIFF"]+=1; continue
    t["below dev"]+=ml and a[0]<top[k[:2]]-1e-4; t["below now"]+=ml and b[0]<top[k[:2]]-1e-4; t["unv dev"]+=a[1]=="unverified"; t["unv now"]+=b[1]=="unverified"; t["same"]+=a[:3]==b[:3]
    if ml and b[0]<a[0]-1e-6: t["WORSE"]+=1; print("WORSE",k,a[:4],b[:4])
    if b[1]=="unverified" and a[1]!="unverified": print("NEWLY UNVERIFIED",k,a[:4],b[:4])
for n,t in T.items(): print(n,{a:b for a,b in t.items() if b})
print("time",sum(v[4] for v in A.values()),sum(v[4] for v in B.values()))

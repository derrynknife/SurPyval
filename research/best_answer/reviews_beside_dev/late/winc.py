import json,collections,glob,sys
L=lambda w:{tuple(r[:3]):r[3:] for f in glob.glob(f"win_{w}_*.jsonl") for r in map(json.loads,open(f))}
A,B=L("sm"),L(sys.argv[1]); print(len(A),len(B)); T=collections.defaultdict(collections.Counter)
for k,b in sorted(B.items()):
    a=A.get(k)
    if a is None: continue
    t=T[k[1]]; t["n"]+=1
    if a[0] is None or b[0] is None:
        t["REF same" if a[1]==b[1] else "REF DIFF"]+=1
        if a[1]!=b[1]: print("REF",k,a[:2],b[:2])
        continue
    d=b[0]-a[0]; t["same" if a[:3]==b[:3] else "level" if abs(d)<1e-5 else "HIGHER" if d>0 else "LOWER"]+=1; t["unv dev"]+=a[1]=="unverified"; t["unv now"]+=b[1]=="unverified"
    if d<-1e-5 or (a[1]!=b[1] and b[1]!="not proven"): print("LOWER" if d<-1e-5 else "label",k,a[:3],b[:3])
for n,t in T.items(): print(n,{a:b for a,b in t.items() if b})
print("time",sum(v[3] for v in A.values()),sum(v[3] for v in B.values()))

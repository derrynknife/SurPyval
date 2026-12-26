import json,collections; L=lambda w:{r[0]:r for i in (0,1) for r in map(json.loads,open(f"s_{w}_{i}.jsonl"))}
A,B=L("a"),L("b"); C=collections.Counter(); ta=tb=0; print(len(A),len(B))
for s,b in B.items():
    a=A.get(s)
    if a is None: continue
    if a[5] is None or b[5] is None: C["REF",a[4]==b[4]]+=1; continue
    ta+=a[8]; tb+=b[8]; d=b[5]-a[5]; C["same" if a[5:7]==b[5:7] else "level" if abs(d)<1e-6 else "HIGHER" if d>0 else "LOWER"]+=1
    if abs(d)>1e-6 or a[4]!=b[4]: print("moved",s,b[1:4],a[4],a[5],["%.3g"%q for q in a[6]],"=>",b[4],b[5],["%.3g"%q for q in b[6]])
    if b[7] and b[7][0]>b[5]+1e-4 and b[4] not in("no finite maximum",): C["a better point is left",b[4]]+=1; print("LEFT",s,b[1:4],b[4],"%.4f"%b[5],["%.3g"%q for q in b[6]],"better %.4f"%b[7][0],["%.3g"%q for q in b[7][1]],"LOOKED" if any("LOOKED" in w for w in b[9]) else "")
print(*C.items(),sep="\n"); print("time",ta,tb)

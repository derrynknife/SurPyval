import json,collections; L=lambda w:{tuple(r[:4]):r for i in (0,1) for r in map(json.loads,open(f"o_{w}_{i}.jsonl"))}
A,B=L("dev2"),L("late"); print(len(A),len(B)); C=collections.Counter(); 
for k in B:
    a,b=A.get(k),B[k]
    if a is None: continue
    if str(b[4]).startswith("REF"): C[b[4]]+=1; continue
    if a[6:8]!=b[6:8]: print("CHANGED",k)
    said=any("No finite maximum" in w for w in b[8]); C[("said" if said else "silent", "H>1e4" if b[5]>1e4 else "H 100-1e4" if b[5]>100 else "H 10-100" if b[5]>10 else "H<10",b[4])]+=1
    if (not said and b[5]>30): print(k,b[4],"H %.3g ll %.6f"%(b[5],-b[6]),b[7],b[8])
for c in sorted(C.items(),key=str): print(*c)

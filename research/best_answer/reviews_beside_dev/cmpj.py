import json,sys,glob,collections,numpy as np
def load(p): 
    d={}
    for f in sorted(glob.glob(p+"_*.jsonl")):
        for l in open(f): r=json.loads(l); d[r["k"]]=r
    return d
A,B=load(sys.argv[1]),load(sys.argv[2]); C=collections.Counter(); T=[]; st=collections.Counter()
print(len(A),len(B))
for k in sorted(A.keys()&B.keys()):
    a,b=A[k],B[k]; assert a["name"]==b["name"]; tag=" ".join(b["name"].split()[1:3]); T.append((b["sec"]-a["sec"],b["sec"]/a["sec"],b["name"],a["sec"],b["sec"]))
    if "err" in a or "err" in b:
        if ("err" in a)!=("err" in b): C["now refused" if "err" in b else "now fitted"]+=1; print("*",b["name"],"\n   A",a.get("err") or (a["ll"],a["max"],a["theta"],a["w"]),"\n   B",b.get("err") or (b["ll"],b["max"],b["theta"],b["w"]))
        elif a["err"]!=b["err"]: C["other words"]+=1; print("~",b["name"],"\n   A",a["err"],"\n   B",b["err"])
        else: C["same refusal"]+=1
        continue
    z=b["ll"]-a["ll"]; C["same" if z==0 else "about same" if abs(z)<1e-7 else "higher" if z>0 else "LOWER"]+=1; st[a["max"]+" -> "+b["max"]]+=1
    dp=0 if not a["p"] or not b["p"] or len(a["p"])!=len(b["p"]) else float(np.nanmax(np.abs(np.array(a["p"])-np.array(b["p"]))/(1e-3+np.abs(np.array(a["p"])))))
    lost=[m for m in a["w"] if m[:60] not in [q[:60] for q in b["w"]]]; new=[m for m in b["w"] if m[:60] not in [q[:60] for q in a["w"]]]
    if abs(z)>=1e-7 or dp>1e-4 or lost or new or (a["max"]!=b["max"] and b["max"]!="verified"):
        print("#",b["name"],"dll %.3g dp %.2g"%(z,dp),a["max"],"->",b["max"],a["theta"],b["theta"],"\n   lost",lost,"\n   new",new)
T.sort(reverse=True); print(dict(C)); print(dict(st)); a=sum(t[3] for t in T); b=sum(t[4] for t in T); print("time",a,b,"median ratio",np.median([t[1] for t in T if t[3]>.02])); 
for t in T[:5]: print("slower %.2f x%.1f %s"%t[:3])

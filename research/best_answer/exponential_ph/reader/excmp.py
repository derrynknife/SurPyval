import json,numpy as np; from collections import Counter
L=lambda w:{(x["s"]):x for i in(0,1) for x in map(json.loads,open(f"../wt/ex_{w}_{i}"))}
a,b=L("sw2"),L("sw")
for i in range(4):
    for l in open(f"../wt/br_{i}"):
        z=json.loads(l); b[z["s"]].pop("own",None); b[z["s"]].update(z); C=Counter(); T=[]; W={k:[] for k in("not own","verified below","verified level?","silent below","exists label","down","up","lost no max","to unverified")}
for s in sorted(a.keys()&b.keys()):
    p,q=a[s],b[s]; C[p["lab"],q["lab"]]+=1; T.append((p["t"],q["t"],s))
    if "ll" not in q: continue
    if "own" in q and abs(q["own"]-q["ll"])>1e-7*(1+abs(q["ll"])): W["not own"].append((s,q["lab"],q["own"],q["ll"]))
    d=q["best"]-q["ll"]
    if q["lab"]=="verified" and d>1e-6: W["verified below"].append((s,q["m"],d))
    if q["lab"]=="not proven" and d>1e-5: W["silent below"].append((s,q["m"],round(d,6),"best is far out" if q["far"]>25 else "peak","dev",p["lab"],round(p["ll"]-q["ll"],6),q["oth"],len(q["w"])))
    if "ll" in p:
        e=q["ll"]-p["ll"]
        if e<-1e-6: W["down"].append((s,e,p["lab"],q["lab"]))
        if e>1e-6: W["up"].append((s,q["m"],round(e,6),p["lab"],q["lab"],"left to best",round(d,7),"far" if q["far"]>25 else ""))
        if p["lab"]=="no finite maximum" and q["lab"]!=p["lab"]: W["lost no max"].append((s,q["m"],q["lab"],round(e,6),"best-this",round(d,6),q["far"]))
        if q["lab"]=="unverified" and p["lab"]!="unverified": W["to unverified"].append((s,q["m"],p["lab"],round(d,8),q["far"]))
print(len(T)); print(*sorted(C.items(),key=str),sep="\n")
for k,v in W.items(): print(k,len(v),*v[:14],sep="\n   ")
t=np.array([x[:2] for x in T]); print("sec sum",t.sum(0),"median",np.median(t,axis=0),"slower by most",sorted([(round(q-p,2),p,q,s) for p,q,s in T],reverse=True)[:5])
print("lower peaks listed",sum(sum(v>0 for v in q.get("oth",[])) for q in b.values()),"before",sum(sum(v>0 for v in q.get("oth",[])) for q in a.values()))

import json,re; from collections import Counter
L=lambda w:{x["s"]:x for x in map(json.loads,open("../wt/th_"+w))}
m,b,o=L("sw"),L("sw2"),L("rec"); K=sorted(m.keys()&b.keys()&o.keys()); C=Counter(); shown=Counter()
short=lambda x:(x["lab"]+("" if "ll" not in x else "")).replace("NoFiniteMaximumError","REFUSED")
R={"REFUSED":0}
for s in K:
    t=(short(b[s]),short(o[s]),short(m[s])); 
    if len(set(t))>1 or len({round(x.get("ll",0),6) for x in(m[s],b[s],o[s])})>1: C[t]+=1
print(len(K),"seeds; batch B | proofs branch -> merged, where not all the same"); [print("  ",k,v) for k,v in C.most_common()]
print("--- merged says less than one parent: warnings lost")
n=0
for s in K:
    nw=lambda x:len(x.get("w",[]))+(x["lab"]=="NoFiniteMaximumError")*9
    lost=[w for w,x in (("B",b[s]),("P",o[s])) if nw(x)>nw(m[s])]
    if lost:
        n+=1
        if n<15: print(s,m[s]["m"],lost,"| B",short(b[s]),b[s].get("ll"),[v[:150] for v in b[s].get("w",[])],"| P",short(o[s]),o[s].get("ll"),[v[:150] for v in o[s].get("w",[])],"| M",short(m[s]),m[s].get("ll"),m[s].get("gap"),[v[:150] for v in m[s].get("w",[])],m[s].get("ex"))
print(n)
print("--- lower than a parent"); 
for s in K:
    for w,x in (("B",b[s]),("P",o[s])):
        if "ll" in x and "ll" in m[s] and m[s]["ll"]<x["ll"]-1e-6: print(s,m[s]["m"],w,short(x),x["ll"],"->",short(m[s]),m[s]["ll"])
print("two warnings:",[(s,m[s]["m"]) for s in K if len(m[s].get("w",[]))>1][:20]); print("sec",[round(sum(x[s]["t"] for s in K)) for x in(b,o,m)])
print("exists contradictions",[(s,m[s]["m"],short(m[s]),m[s].get("ex")) for s in K if (m[s]["lab"]=="verified" and m[s].get("ex") is False) or (m[s]["lab"]=="no finite maximum" and m[s].get("ex") is True)][:10])

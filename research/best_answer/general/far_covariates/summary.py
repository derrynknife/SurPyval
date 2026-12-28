import json,glob,numpy as np
from collections import Counter,defaultdict
exec(open("cmp.py").read().split("C=Counter()")[0]); src=open("cmp.py").read(); exec(src[src.index("def far"):src.index("for k,r in sorted")])
CL=('WeibullPH','ExponentialPH','GompertzPH','WeibullAFT','LogNormalAFT','LogLogisticAFT','GammaAFT','LogisticPO','LogLogisticPO','ExponentialAH','WeibullFrailty','ExponentialFrailty')
fr=lambda k:"Frailty" in k
rows=[];T=Counter();fits=Counter()
for k,r in sorted(N.items()):
    g=r["given"]; o=O.get(k,{}).get("given")
    for tag,b in ((("off",r["off"]),) if k[0] in CL else ())+((("0.36",o),) if o else ()):
        if "v" not in g["fit"] or "v" not in b["fit"]: fits[tag,k[0],"one refused" if ("v" in g["fit"])!=("v" in b["fit"]) else "both refused"]+=1; continue
        d=g["fit"]["v"][0]-b["fit"]["v"][0]; same=abs(d)<=1e-6*max(1,abs(b["fit"]["v"][0]))
        if not same: fits[tag,k[0],"given WORSE" if d>0 else "given better","fit warned" if g["fit"]["w"] else "QUIET",g["max"]]+=1; continue
        for q,a in g.items():
            if q in("fit","max") or q not in b: continue
            if any("Late" in v.get("e","") for v in(a,b[q])): continue
            T[tag,q.split()[-1],"frailty" if fr(k[0]) else "regression","compared"]+=1
            f=far(a,b[q])
            if f>1e-6 and not g["fit"]["w"]:
                quiet=not a["w"]; T[tag,q.split()[-1],"frailty" if fr(k[0]) else "regression","quiet" if quiet else "warned",">1e-3" if f>1e-3 else "1e-6 to 1e-3"]+=1
                if quiet and f>1e-3: rows.append((tag,q,k,r["shift"],r["N"],a.get("v") or a.get("e"),b[q].get("v") or b[q].get("e"),f,[w[:60] for w in b[q]["w"]],g["max"], None if o is None or q not in o else (o[q].get("v") or o[q].get("e"),[w[:40] for w in o[q]["w"]])))
for c,v in sorted(fits.items()): print(v,c)
print()
for c,v in sorted(T.items()): print(v,c)
print()
for z in rows:
    if z[1].endswith("lr") or not fr(z[2][0]): print(*z,sep=" | ")
print(); print("Wald, frailty, quiet >1e-3:",sum(1 for z in rows if z[1].endswith("wald") and fr(z[2][0])))

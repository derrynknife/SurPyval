import json,numpy as np
from collections import Counter
def rd(f): return {(d["q"],d["pen"],d["s"]):d for l in open(f) if l.startswith("{") for d in [json.loads(l)]}
R={k:rd("o."+k) for k in("dev.new","dev.old","flat.new","flat.old")}
ok=("not proven","verified")
for v in R:
    T=Counter()
    for k,d in R[v].items():
        if d["max"] in ok and k[0]=="CoxPH" and k[1] in("plain","0","1e-14","group"): T["Cox passes, runs off" if d["out"] else "Cox passes, right"]+=1
        if d["max"]=="unverified" and k[0]=="CoxPH" and not d["out"]: T["Cox unverified though a peak"]+=1
        if d["max"] in ok and d["b"] and max(map(abs,d["b"]))>8 and k[1]!="1e-8": T["passes with a coefficient above 8 sd: "+k[0]]+=1
    print(v,dict(T))
print("labels that differ by processor: dev",sum(R["dev.new"][k]["max"]!=R["dev.old"].get(k,{"max":0})["max"] for k in R["dev.new"] if k in R["dev.old"]),"flat",sum(R["flat.new"][k]["max"]!=R["flat.old"][k]["max"] for k in R["flat.new"] if k in R["flat.old"]))
for k in R["flat.new"]:
    if k in R["flat.old"] and R["flat.new"][k]["max"]!=R["flat.old"][k]["max"]: print("  ",k,R["flat.new"][k]["max"],R["flat.old"][k]["max"],np.round(R["flat.new"][k]["b"],2),R["flat.new"][k]["out"])
for v in ("new","old"):
    for k,d in R["flat."+v].items():
        a=R["dev."+v].get(k)
        if a and a["max"]!=d["max"]: print("dev->flat",v,k,a["max"],"->",d["max"],np.round(d["b"],2),"runs off" if d["out"] else "peak")
for k,d in R["flat.new"].items():
    if d["max"] in ok and d["b"] and max(map(abs,d["b"]))>8 and k[1]!="1e-8": print("far",k,d["max"],np.round(d["b"],2),"runs off" if d["out"] else "-","%.6f"%d["nll"])

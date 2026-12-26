import json,glob,collections
R=[json.loads(l) for f in glob.glob("o.*") for l in open(f)]
T=[o for o in R if o["exists"] is True and "ll" in o]; print("fits with a best answer",len(T),"largest rise",max(max(u[1] for u in o["caps"])-o["ll"] for o in T),"largest short",max(o["ll"]-max(u[1] for u in o["caps"]) for o in T),"agree within",max(abs(o["same"]) for o in T),"largest gap",max(o["gap"] for o in T if o["gap"]))
P=[o for o in R if o["exists"] is True and "ll" not in o]; print("many",len(P),"spread",max(max(u[1] for u in o["caps"])-min(u[1] for u in o["caps"]) for o in P))
print([ (o["s"],o["pair"],o["caps"]) for o in R if o["s"] in(102,25)]); print("slowest",sorted(o.get("t",0) for o in R)[-5:])

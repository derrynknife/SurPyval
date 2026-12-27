import json; from collections import Counter
def L(f):
    o={}
    for i in(0,1):
        for l in open(f"../wt/{f}_{i}"):
            try: x=json.loads(l); o[x["s"]]=x
            except Exception: pass
    return o
M,R,E=L("em_sw"),L("em_sw2"),L("ex_sw"); print(len(M),len(R),len(E)); br={z["s"]:z for i in range(4) for z in map(json.loads,open(f"../wt/br_{i}"))}
d=[(s,E[s]["lab"],E[s].get("ll"),"->",M[s]["lab"],M[s].get("ll"),M[s].get("msg","")[:120]) for s in M if (E[s]["lab"],round(E[s].get("ll",0),7),[round(v,5) for v in E[s].get("oth",[])],[w[:120] for w in E[s].get("w",[])])!=(M[s]["lab"],round(M[s].get("ll",0),7),[round(v,5) for v in M[s].get("oth",[])],[w[:120] for w in M[s].get("w",[])])]
print("merge beside c75b37ee4, differing:",len(d),*d[:12],sep="\n")
C=Counter((R[s]["lab"],M[s]["lab"]) for s in M if s in R); print("batch R -> merge",*C.items(),sep="\n")
print("lower than batch R",[(s,M[s]["ll"]-R[s]["ll"],R[s]["lab"],M[s]["lab"]) for s in M if s in R and "ll" in M[s] and "ll" in R[s] and M[s]["ll"]<R[s]["ll"]-1e-6])
print("silent below",[(s,br[s]["best"]-M[s]["ll"]) for s in M if M[s]["lab"] in("not proven","verified") and br[s]["best"]>M[s]["ll"]+1e-5]); print("sec",sum(x["t"] for x in M.values()),sum(x["t"] for x in E.values()))

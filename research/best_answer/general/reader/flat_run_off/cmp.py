import json,glob,numpy as np
from collections import Counter
def rd(v): return {(d["q"],d["pen"],d["s"]):d for f in glob.glob(f"r.{v}.*") for l in open(f) if l.startswith("{") for d in [json.loads(l)]}
A,B=rd("dev"),rd("flat"); T=Counter()
for k in sorted(A.keys()&B.keys()):
    a,b=A[k],B[k]
    if a["max"]!=b["max"]:
        T[(k[0],k[1],a["max"],b["max"],a["k"])]+=1
        print(k,a["k"],a["max"],"->",b["max"],"std coef",np.round(np.array(b["b"])*np.array(b["sd"]),3) if b["b"] else "", "nll",a["nll"],b["nll"])
    elif a["b"]!=b["b"]: T["answer differs"]+=1
print(len(A),len(B)); [print(v,k) for k,v in T.items()]

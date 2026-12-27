import pickle,sys,numpy as np
from collections import Counter
for s in sys.argv[1:]:
    D,N=[pickle.load(open(f"on_{t}_{s}.pkl","rb")) for t in("d4" if s[0]=="C" else "d2","og")]
    C=Counter(); T=[0,0]
    for k in N:
        if k not in D: continue
        a,b=D[k],N[k]; T[0]+=a["t"];T[1]+=b["t"]
        a["w"]=[w for w in a["w"] if "encountered" not in w]; b["w"]=[w for w in b["w"] if "encountered" not in w]
        mv=None if a["v"] is None or b["v"] is None else b["v"]-a["v"]
        q="err" if mv is None else "up" if mv>1e-5 else "down" if mv<-1e-5 else "same"
        C[k[1],a["m"],"->",b["m"],b["ex"],q,len(a["w"]),len(b["w"])]+=1
        if q in("up","down") or a["m"]!=b["m"] or len(b["w"])>len(a["w"]) or (b["ex"] and b["m"]=="no finite maximum") or len(b["w"])>1:
            print(s,k,a["m"],"->",b["m"],b["ex"],q,mv,np.round(b["p"],3) if b["p"] is not None else "","dev p",np.round(a["p"],3) if a["p"] is not None else "", "others",[round(q[1],3) for q in b["o"]])
            for w in b["w"]: print("     new:",w[:260])
    print(s,"time",T,sum(C.values()))
    for q in sorted(C.items(),key=str): print(q)

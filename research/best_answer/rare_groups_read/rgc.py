import pickle,numpy as np
from collections import Counter
D,N=[pickle.load(open(f"rg_{t}.pkl","rb")) for t in("og","ra")];C=Counter();T=[];sh=[]
for k in N:
    if k not in D: continue
    a,b=D[k],N[k];T.append((a["t"],b["t"])); sh.append(b["share"])
    if (a["p"] is None)!=(b["p"] is None) or (a["p"] is not None and not np.allclose(a["p"],b["p"],rtol=1e-9,equal_nan=True)): print("ESTIMATE",k,a["p"],b["p"],a["e"],b["e"])
    if a["m"]!=b["m"]:
        L=b["lim"]; C[k[1],a["m"],"->",b["m"],b["ex"]]+=1
        print(k,a["m"],"->",b["m"],b["ex"],"fit",round(b["v"],6),"limit",L and round(L[0],6),L and L[1:],"reached by members",b.get("reach"),np.round(b["p"],3)); print("    ",b["w"][0][:330])
    elif a["w"]!=b["w"]: print("WORDS",k,a["m"],a["w"],b["w"])
    if b["ex"] and b["m"]=="no finite maximum": print("DENIES",k)
    if b.get("reach") is not None and b["lim"][0]>b["reach"]+1e-3: print("LIMIT HIGHER THAN MY SEARCH",k,b["lim"],b["reach"],b["v"])
T=np.array(T);print(len(T),"time",T.sum(0),"share of fit: median",np.median(sh),"max",max(sh))
for q in sorted(C.items(),key=str): print(q)

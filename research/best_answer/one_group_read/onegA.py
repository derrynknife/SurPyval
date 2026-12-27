import pickle,numpy as np
from collections import Counter
from oneg_true import truth
D,N=[pickle.load(open(f"on_{t}_A.pkl","rb")) for t in("d2","og")]
C=Counter();print(len(D),len(N))
for k in N:
    if k not in D: continue
    a,b=D[k],N[k]; C["labels",a["m"],b["m"]]+=1
    rare=any("failures become rare" in w for w in b["w"])
    if b["v"] is None or not np.any(np.isfinite(b["d"]["tr"])): continue
    v,sh,off,_=truth(b["d"])
    gap=v-b["v"]
    kind="end" if off=="end" else "none" if any(off) else "best"
    C["new",b["m"],"RARE" if rare else "-",kind,b["ex"],"at top" if gap<1e-5 else "below"]+=1
    if a["v"] is not None and b["v"]<a["v"]-1e-6: print("worse",k,a["v"],b["v"],a["m"],b["m"])
    if (rare and kind!="none") or (not rare and kind=="none") or gap>1e-5 or gap<-1e-5 or(len(b["w"])>len(a["w"])): print(k,b["m"],b["ex"],"rare" if rare else "",kind,"top %.6f at %.4g fit %.6f"%(v,sh,b["v"]),"dev",a["v"],a["m"],len(a["w"]),"->",len(b["w"]),np.round(b["p"],3))
for q in sorted(C.items(),key=str): print(q)

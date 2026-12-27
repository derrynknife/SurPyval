import pickle,sys,numpy as np
from collections import Counter
D,N=[pickle.load(open(f,"rb")) for f in sys.argv[1:3]]; full=len(sys.argv)>3
C=Counter();T=[];print(len(D),len(N))
cl=lambda w:[q for q in w if "encountered" not in q and "Deprec" not in q]
for k in N:
    if k not in D: continue
    a,b=D[k],N[k]; a["w"],b["w"]=cl(a["w"]),cl(b["w"]); T.append((a["t"],b["t"],k))
    mv=None if a["v"] is None or b["v"] is None else b["v"]-a["v"]
    q="err" if mv is None else "up" if mv>1e-5 else "down" if mv<-1e-5 else "same"
    C[k[1],a["m"],"->",b["m"],b["ex"],q,len(a["w"]),len(b["w"])]+=1
    if q=="down" or q=="up" or (b["v"] is None and a["v"] is not None and "ocal max" not in a["m"] and "no finite" not in a["m"]) or (a["w"] and not b["w"] and b["v"] is not None) or (b["w"] and not a["w"]):
        print(k,a["m"],"->",b["m"],b["ex"],q,mv,"dev",None if a["p"] is None else np.round(a["p"],4),"new",None if b["p"] is None else np.round(b["p"],4),b["e"][:200])
        for w in a["w"]: print("    old:",w[:230])
        for w in b["w"]: print("    new:",w[:330])
T=np.array([t[:2] for t in T]);print("total s",T.sum(0),"new max",T[:,1].max(),"slow (>3x and >10 s)",int(np.sum((T[:,1]>3*T[:,0])&(T[:,1]>10))),"median ratio",np.median(T[:,1]/T[:,0]),"99% ratio",np.quantile(T[:,1]/T[:,0],.99))
for q in sorted(C.items(),key=str): print(q)

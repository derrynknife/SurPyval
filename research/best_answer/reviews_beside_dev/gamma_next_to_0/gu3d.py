import json,sys,numpy as np; sys.path.insert(0,"rest"); from gu3 import case,LL
from collections import Counter
for t in(sys.argv[1:] or ("gb","gu")):
    D=[json.loads(s) for s in open(f"rest/gu3_{t}.jsonl")]; o=[];near=0
    for d in D:
        if "p" not in d or not min(d["p"])>0: continue
        X,c,n,tl,tr,R=case(d["i"]); v=float(LL(d["p"][0],np.log(d["p"][1]),X,c,n,tl,tr)); u=bool((np.r_[X[:,0],tl[tl>0]]*d["p"][1]<2.3e-308).any()); near+=u; e=d["ll"]-v; o.append((abs(e)>1e-7*max(1,abs(v)),e,u,d["i"],d["mx"],d["kind"],d["win"],d["p"]))
    print(t,len(o),"with an age next to 0:",near,"value off:",sum(q[0] for q in o),[q[1:7] for q in o if q[0]][:12]); print("  labels where next to 0",Counter(q[4] for q in o if q[2]))

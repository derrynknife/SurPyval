import json,glob,sys,re
import numpy as np
from collections import Counter
def rd(b,v):
    o={}
    for f in glob.glob(f"r.{b}.{v}.*"):
        for l in open(f):
            if l.startswith("{"): d=json.loads(l); o[(d["name"],d["seed"])]=d
    return o
ok=("verified","not proven")
for b in ["regressions","additive-distributional","multistate","equivalence-ageing","larger-families","frailty","gamma-beta","truncated","other-measures"]:
    A,B=rd(b,"dev"),rd(b,"br"); n=Counter(); show=[]
    for k in A.keys()&B.keys():
        a,q=A[k],B[k]; n["both"]+=1
        if q["max"]=="SLOW" or a["max"]=="SLOW": n["slow"]+=1; continue
        ra,rq=a["max"].startswith("RAISES"),q["max"].startswith("RAISES")
        if ra or rq:
            if ra!=rq: n["refusal differs"]+=1; show.append((k,a["shape"],"REFUSAL",a["max"],q["max"],(q if rq else a).get("msg","")[:100],(a if rq else q).get("p"),(a if rq else q)["warn"][:1]))
            continue
        pa,pq=np.array(a["p"]),np.array(q["p"])
        same=pa.shape==pq.shape and np.allclose(pa,pq,rtol=.01,atol=1e-3,equal_nan=True)
        dn=(a["nll"] or 0)-(q["nll"] or 0)
        if not same: n["moved"]+=1; show.append((k,a["shape"],"MOVED",a["max"]+"->"+q["max"],"gain %.4g"%dn,np.array2string(pa,precision=3)+" -> "+np.array2string(pq,precision=3),"ex",q["ex"],"warn dev/br",len(a["warn"]),q["warn"][:1]))
        elif a["max"] in ok and q["max"] not in ok or bool(a["warn"])!=bool(q["warn"]): n["label/warn"]+=1; show.append((k,a["shape"],"LABEL",a["max"]+"->"+q["max"],"ex",q["ex"],np.round(pq,3).tolist(),a["warn"][:1],q["warn"][:1]))
    print("\n##",b,dict(n)); 
    for s in sorted(show,key=lambda s:(s[2],str(s[0]))): print("  ",*s)

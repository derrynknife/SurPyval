import json,glob,sys,numpy as np
from collections import Counter
W="/tmp/claude-0/s/744131240918/scratchpad/w/sw/"; load=lambda p:{(r["model"],r["seed"]):r for f in glob.glob(W+p) for r in map(json.loads,open(f))}
N,O=load("new_*"),load("old_*"); C=Counter()
def show(k,q,a,b,d,tag):
    r=N[k]; print(f'{tag} {k[0]} seed {k[1]} shift {r["shift"]:.0f} N {r["N"]} p {r["p"]} wide {r["wide"]} | {q}: {a.get("v") or a.get("e")} against {b.get("v") or b.get("e")} | {d:.2g} of the width | warned {[w[:70] for w in a["w"]]} / {[w[:70] for w in b["w"]]} | {r["given"].get("max")}')
def far(a,b,lim=1e-6):
    if "v" not in a or "v" not in b: return np.inf if ("v" in a)!=("v" in b) else 0.
    x,y=np.array(a["v"]),np.array(b["v"]); same=(x==y)|(np.isnan(x)&np.isnan(y)); 
    if same.all(): return 0.
    f=np.isfinite(x)&np.isfinite(y); w=min([v for v in(np.ptp(x),np.ptp(y)) if np.isfinite(v)] or [max(1e-300,np.abs(np.concatenate([x[f],y[f]])).max(initial=1))])
    return float(np.max(np.where(same,0,np.where(f,np.abs(x-y)/max(w,1e-300),np.inf))))
for k,r in sorted(N.items()):
    CLOSED=('WeibullPH','ExponentialPH','GompertzPH','WeibullAFT','LogNormalAFT','LogLogisticAFT','GammaAFT','LogisticPO','LogLogisticPO','ExponentialAH','WeibullFrailty','ExponentialFrailty')
    pairs=([("off",r.get("off"))] if k[0] in CLOSED else [])+([("0.36",O[k]["given"])] if k in O else [])
    for tag,other in pairs:
        if other is None: continue
        for q,a in r["given"].items():
            if q=="max" or q not in other or not isinstance(a,dict): continue
            b=other[q]; late=any("Late" in v.get("e","") for v in(a,b))
            d=far(a,b); C[tag,"compared"]+=1
            if late: C[tag,"over 40 s"]+=1; continue
            if q=="fit":
                if d and "v" in a and "v" in b and abs(a["v"][0]-b["v"][0])>1e-7*max(1,abs(b["v"][0])): show(k,q,a,b,d,tag+" FIT")
                if ("v" in a)!=("v" in b): C[tag,"fitted by one only: "+k[0]+" "+(a.get("e")or b.get("e"))[:60]]+=1
                continue
            if d>1e-6:
                quiet=not a["w"]; C[tag,"apart, "+("quiet" if quiet else "warned")]+=1; C[tag,q.split()[-1],"worst decade",int(np.ceil(np.log10(d))) if np.isfinite(d) else 99]+=1
                if (quiet and d>float(sys.argv[1])): show(k,q,a,b,d,tag)
for c,v in sorted(C.items(),key=str): print(v,c)

"""The table of what compare.py wrote."""
import json,sys
import numpy as np
from collections import defaultdict
R=defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        r=json.loads(l)
        if "what" in r: R[r["family"]].append(r)
        else: print(r)
print("family           bounds  calls today/walk   s today/walk  | ends trusted  calls/end | trusted & short of far, worst | API ends differ >1e-6 rel (today wider / walk wider)")
for k,v in R.items():
    E=[e for r in v for e in r["ends"]]; T=[e for e in E if not e["why"]]
    sh=[(e["far"]-e["walk"])*e["d"]/max(1,abs(e["walk"])) for e in T if np.isfinite(e["far"])]
    tod=[(e["today"]-e["walk"])*e["d"]/max(1,abs(e["walk"])) for e in T if np.isfinite(e["today"])]
    a=b=0;bad=[]
    for r in v:
        x,y=r["today"],r["walk"]
        if isinstance(x,str) or isinstance(y,str):
            if x!=y: bad.append((r["seed"],r["what"],x,y)); 
            continue
        for i,(p,q) in enumerate(zip(x,y)):
            if p==q or (np.isnan(p) and np.isnan(q)): continue
            g=(p-q)*(1 if i else -1)/max(abs(q),1e-12) if np.isfinite(p) and np.isfinite(q) else np.inf
            if not abs(g)<1e-6: a+=g>0; b+=g<0; bad.append((r["seed"],r["what"],i,p,q))
    m=lambda n:np.median([r[n] for r in v])
    print(f"{k:16s} {len(v):4d}  {m('today_calls'):7.0f} /{m('walk_calls'):6.0f}  {sum(r['today_s'] for r in v):6.2f} /{sum(r['walk_s'] for r in v):6.2f} | {len(T)}/{len(E)}  {np.median([e['calls'] for e in E] or [0]):5.0f} | {sum(np.array(sh)>1e-6)} {max(sh,default=0):.1e}  today beyond walk {max(tod,default=0):.1e} walk beyond today {max([-t for t in tod],default=0):.1e} | {a}/{b}")
    w=defaultdict(int)
    for e in E: w[e["why"]]+=1
    print("      ",dict(w))
    for x in bad[:6]: print("       ",x)

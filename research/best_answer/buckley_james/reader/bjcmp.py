import json,sys
from collections import Counter
S="../wt/"; L=lambda w:{x[0]:x for i in(0,1) for x in map(json.loads,open(f"{S}bj_{w}_{i}"))}
a,b=L("sw2"),L("sw"); C=Counter(); bad=[]; worst=[0,0]
for s in a.keys()&b.keys():
    p,q=a[s],b[s]
    if len(p)==3 or len(q)==3: C["refused",p[1:]==q[1:]]+=1; continue
    C["bits and rounds the same",p[1:3]==q[1:3]]+=1; C["label dev, new",p[3],q[3]]+=1; C["warned new",q[3],sum("converge" in m for m in q[4])]+=1
    C["other warnings the same",[m for m in p[4] if "converge" not in m]==[m for m in q[4] if "converge" not in m]]+=1
    if len(q)>5:
        C["answer itself off by 1e-5 or more",q[5]>=1e-5]+=1; worst=[max(worst[0],q[5]),max(worst[1],q[6])]
        if q[6]>3e-5: bad.append((s,q[2],q[5:]))
print(len(a),len(b)); print(*sorted(map(str,C.items())),sep="\n"); print("worst step at the answer, worst distance of 0 from the hull",worst); print(len(bad),bad[:8])

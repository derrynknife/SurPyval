import json
from collections import Counter
R=lambda f:{json.loads(l)[0]:json.loads(l) for l in open(f) if l.endswith("\n")}
a,b=R("lim_new"),R("lim_dev"); C=Counter(); 
for s in a:
    if s not in b: continue
    k=a[s][1]; x,y,fr=a[s][6],b[s][6],a[s][7]; C[(k,y[0],"->",x[0])]+=1
for q,v in sorted(C.items(),key=str): print(v,q)
print("--- accepted, against the free fit")
for s in a:
    x,fr=a[s][6],a[s][7]
    if x[0] in("verified","not proven","local maximum") and fr:
        if fr[1] is None or fr[0] not in("verified","not proven") or abs(x[1]-fr[1])>1e-6*max(1,abs(fr[1])*1e-3): print(a[s][:6],x,"FREE",fr,"DEV",(b.get(s) or [0]*8)[6])

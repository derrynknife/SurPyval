import json,glob,numpy as np; from collections import Counter
L=lambda w:{x[0]:x for f in sorted(glob.glob(f"../wt/pn/{w}?")) for x in map(json.loads,open(f))}
n=L("new")
for nm in ("dev","old"):
    a=L(nm); C=Counter(); T=[0,0]; K=sorted(a.keys()&n.keys()); W=[]
    for s in K:
        p,q=a[s],n[s]; T[0]+=p[7]; T[1]+=q[7]; W.append((round(q[7]-p[7],1),s,p[7])); hp,hq=[x[5][1] if len(x[5])==3 else None for x in (p,q)]
        d="err" if hp is None or hq is None else hp-hq; C[p[5][0],q[5][0],d if d=="err" else "same" if abs(d)<1e-6 else "UP" if d>0 else "DOWN"]+=1
        if d=="err" and hp!=hq or d!="err" and abs(d)>=1e-6 or p[5][0]!=q[5][0]: print(nm,s,q[1:5],p[5][:2] if hp is not None else p[5],"->",q[5][:2] if hq is not None else q[5],"" if d=="err" else "%+.6f"%d,[m[:60] for m in q[6]][:2],p[7],q[7])
    print("##",nm,len(K),T,sorted(W,reverse=True)[:4]); [print(*x) for x in C.items()]

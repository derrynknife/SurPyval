import json,numpy as np; from collections import Counter
L=lambda f:{x[0]:x for x in map(json.loads,open("../wt/gp/"+f))}
a,b=L("old"),L("new"); C=Counter(); T=[0,0]; shown=Counter()
for s in sorted(a.keys()&b.keys()):
    for p,q in zip(a[s][3],b[s][3]):
        e=p[:-1]==q[:-1]; k=(a[s][1],p[0],str(p[1])[:22] if p[0]!="boot" else "",str(q[1])[:22] if p[0]!="boot" else "","same" if e else "DIFF"); C[k]+=1
        if len(p)>3: T[0]+=p[-1]; T[1]+=q[-1]
        if not e:
            shown[k]+=1
            if shown[k]<4: print(s,a[s][2],k,p[2:6],"->",q[2:6])
print(len(a.keys()&b.keys()),T); [print(*x) for x in sorted(C.items())]

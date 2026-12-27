import json; from collections import Counter
def L(w):
    o={}
    for k in "01":
        for l in open(f"../wt/p18_{w}{k}"):
            try: x=json.loads(l); o[x[0],x[1]]=x
            except Exception: pass
    return o
a,b=L("old"),L("new"); C=Counter()
for k in sorted(a.keys()&b.keys()):
    p,q=a[k],b[k]; same=p[2:4]==q[2:4]; C[k[1],p[2][0],q[2][0],"same" if same else "DIFFERS"]+=1
    if not same: print(k,p[2][:3],"->",q[2][:3],q[3][:1] if p[2][0]!=q[2][0] else [(x,p[2][3].get(x),q[2][3].get(x)) for x in q[2][3] if p[2][3].get(x)!=q[2][3][x]] if len(p[2])>3 else "", p[3]==q[3], p[2][4:]==q[2][4:])
for x in sorted(C.items()): print(*x)

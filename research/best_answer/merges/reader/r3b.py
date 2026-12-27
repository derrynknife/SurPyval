import json
def L(d,w):
    o={}
    for i in "01":
        for l in open(f"../wt/{d}bk_{w}_{i}"):
            try: x=json.loads(l); o[x[0],x[1]]=x
            except Exception: pass
    return o
for A,B,t in ((L("","sw"),L("r3/","sw"),"0e0e -> R3"),(L("","sw2"),L("r3/","sw2"),"e809 -> R2")):
    n=d=0
    for k in sorted(A.keys()&B.keys()):
        p,q=A[k],B[k]; n+=1
        if p[2:-1]!=q[2:-1]: d+=1; print(t,k,p[2:4] if len(p)==8 else p[2][:80],q[2:4] if len(q)==8 else q[2][:80],"messages differ" if p[-2]!=q[-2] else "",[m[:140] for m in q[-2]] if d<12 else "")
    print(t,n,d)
from collections import Counter
for A,B,t in ((L("","sw"),L("r3/","sw"),"0e0e -> R3"),(L("","sw2"),L("r3/","sw2"),"e809 -> R2")):
    C=Counter(); 
    for k in A.keys()&B.keys():
        p,q=A[k],B[k]
        if p[2:-1]!=q[2:-1]:
            C[k[1],p[2][:22],q[2][:22],"height" if len(p)==len(q)==8 and abs(p[3]-q[3])>1e-7 else ""]+=1
            if p[2] in("verified",) or q[2]=="unverified" or (len(p)==len(q)==8 and abs(p[3]-q[3])>1e-7): print("LOOK",t,k,p[2:4],q[2:4],q[-2])
    print("##",t); [print(*x) for x in sorted(C.items())]
a,b=L("","sw"),L("r3/","sw"); M=lambda o,b:{k for k in b if k in o and o[k][2:-1]!=b[k][2:-1]}
print("moved set same:",M(L("","sw2"),a)==M(L("r3/","sw2"),b),len(M(L("r3/","sw2"),b)))

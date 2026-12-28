import json; from collections import Counter
def L(d,w="sw"):
    o={}
    for i in "01":
        for l in open(f"../wt/{d}/bk_{w}_{i}"):
            try: x=json.loads(l); o[x[0],x[1]]=x
            except Exception: pass
    return o
a,b,d=L("r4"),L("r5"),L("r5","sw2"); C=Counter()
for k in sorted(a.keys()&b.keys()):
    p,q=a[k],b[k]
    if p[2:-1]!=q[2:-1]:
        h=len(p)==len(q)==8 and abs(p[3]-q[3])>1e-7; same=k in d and d[k][2:-1]==q[2:-1]; C[p[2][:18],q[2][:18],"height" if h else "","words only" if p[2:-2]==q[2:-2] else "","dev alone: same" if same else "dev alone: OTHER"]+=1
        if not same: print(k,p[2:4],q[2:4],d.get(k,[0]*4)[2:4],q[-2][:1],d.get(k,[0]*4)[-2][:1])
print("R3 before/after join",len(a.keys()&b.keys())); [print(*x) for x in C.items()]
C=Counter()
for k in sorted(d.keys()&b.keys()):
    p,q=d[k],b[k]
    if p[2:-1]!=q[2:-1]:
        h=len(p)==len(q)==8 and q[3]-p[3]; C[k[1],p[2][:18],q[2][:18],"up" if h>1e-6 else "DOWN" if h<-1e-6 else "level"]+=1
        if h<-1e-6: print("DOWN",k,p[2:5],q[2:5])
print("dev / R3",len(d.keys()&b.keys())); [print(*x) for x in sorted(C.items())]
print("time dev, R3",sum(x[-1] for x in d.values()),sum(x[-1] for x in b.values()), sorted([(round(b[k][-1]-d[k][-1],1),k,d[k][-1]) for k in b if k in d],reverse=True)[:5])

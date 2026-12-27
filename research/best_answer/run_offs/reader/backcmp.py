import json,sys,numpy as np; from collections import Counter
S=sys.argv[1]; suf=sys.argv[2:] or ["_0","_1"]
def L(w):
    o={}
    for i in suf:
        for l in open(f"{S}/bk_{w}{i}"):
            try: x=json.loads(l); o[x[0],x[1]]=x
            except Exception: pass
    return o
a,b=L("sw2"),L("sw"); C=Counter(); M=[]; T=[]
for k in sorted(a.keys()&b.keys()):
    p,q=a[k],b[k]; T.append((p[-1],q[-1],k)); f=lambda x:x[2] if len(x)==8 else x[2].split(":")[0]
    same=p[2:-1]==q[2:-1]; C[f(p),f(q),"same" if same else "DIFFERS"]+=1
    if not same: M.append((k,p,q))
print(len(a),len(b),len(T)); print(*sorted(map(str,C.items())),sep="\n")
for k,p,q in M: print(k,"|",p[2][:60],p[3] if len(p)==8 else "",np.round(p[4],3).tolist() if len(p)==8 else "","->",q[2][:60],q[3] if len(q)==8 else "",np.round(q[4],3).tolist() if len(q)==8 else "", "" if len(p)<8 or len(q)<8 else "UP %.6g"%(q[3]-p[3]),"| new says:",[m[:110] for m in q[-2]])
t=np.array([x[:2] for x in T]); print("seconds",t.sum(0),"worst ratio where 1 s more:",sorted([(round(q/p,1),p,q,k) for p,q,k in T if q-p>1],reverse=True)[:6],"most added",sorted([(round(q-p,2),p,q,k) for p,q,k in T],reverse=True)[:5])

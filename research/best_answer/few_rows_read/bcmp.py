import pickle,sys,numpy as np,collections
a,b=(pickle.load(open(f,"rb")) for f in sys.argv[1:3])
D=collections.defaultdict(list); N=collections.Counter(); Ty=collections.Counter(); E=collections.Counter()
for k in a:
    N[k[0]]+=1; u,v=a[k],b[k]
    if u[0]=="ERR" or v[0]=="ERR":
        if u!=v: D[k[0]].append((k,u if u[0]=="ERR" else 'ok',v if v[0]=="ERR" else 'ok'))
        else: E[k[0],u[1]]+=1
        continue
    L=(u,v) if isinstance(u,list) else ([u],[v])
    for p,q in zip(*L):
        P,Q=np.frombuffer(p[1]),np.frombuffer(q[1])
        if p[0]!=q[0] or not np.array_equal(P,Q,equal_nan=True):
            m=~((P==Q)|(np.isnan(P)&np.isnan(Q))) if P.shape==Q.shape else None
            D[k[0]].append((k,p[0],q[0],P[m][:2],Q[m][:2]) if m is not None else (k,p[0],q[0])); break
        if p[2]!=q[2]: Ty[k[0],p[2],q[2]]+=1
print("n",sum(N.values()),"differ",{k:len(v) for k,v in D.items()}); [print("  ",x) for v in D.values() for x in v[:4]]
print("types",dict(Ty)); print("both raise",dict(E))

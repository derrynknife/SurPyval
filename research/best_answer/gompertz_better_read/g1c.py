import pickle,collections; S=""
D={d:{k:v for p in "01" for k,v in pickle.load(open(S+f"g1_{d}{p}.pkl","rb")).items()} for d in("gz4","dn2","r36")}
a,b,c=D["gz4"],D["dn2"],D["r36"]; print(len(a),"time",[round(sum(v[1] for v in X.values()),1) for X in(a,b,c)])
lab=collections.Counter(); low=[]
for k in a:
    u,v,w=a[k][0],b[k][0],c[k][0]
    if u!=v: lab[u[:40] if isinstance(u,str) else u[1],"was",v[:40] if isinstance(v,str) else v[1]]+=1; print(k,u if isinstance(u,str) else (round(u[0],6),u[1],u[2]),"was",v if isinstance(v,str) else (round(v[0],6),v[1],v[2],len(v[3])),"0.36",w if isinstance(w,str) else (round(w[0],6),w[1]))
    for nm,z in(("dev",v),("0.36",w)):
        if not isinstance(u,str) and not isinstance(z,str) and u[0]>z[0]+1e-6: low.append((k,nm,u[:3],z[:3]))
print(lab); print("lower:"); print(*low[:15],sep="\n")

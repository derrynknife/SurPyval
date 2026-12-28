import pickle,os,collections,sys
S=""
for k in "GA":
    D={}
    for d in("gz","dn2","r36"):
        D[d]={}
        for p in "01":
            f=S+f"g_{d}{k}{p}.pkl"
            if os.path.exists(f): D[d].update(pickle.load(open(f,"rb")))
    a,b,c=D["gz"],D["dn2"],D["r36"]; K=[q for q in a if q in b]; print("=====",k,len(K),"time",[round(sum(X[q][1] for q in K if q in X)) for X in(a,b,c)])
    same=[q for q in K if a[q][0]==b[q][0]]; print("identical",len(same)); lab=collections.Counter()
    low=[];
    for q in K:
        u,v=a[q][0],b[q][0]; w=c.get(q,(None,))[0]
        if u==v: 
            pass
        else:
            if isinstance(u,str) or isinstance(v,str): lab[(u if isinstance(u,str) else u[1])[:50],"was",(v if isinstance(v,str) else v[1])[:50]]+=1
            else:
                lab[u[1],"was",v[1]]+=1; print("  ",q,"%.6f was %.6f (0.36 %s)"%(u[0],v[0],w if w is None or isinstance(w,str) else "%.6f %s"%w[:2]),u[1],"was",v[1],u[2][:4],round(a[q][1],1),round(b[q][1],1))
        if not isinstance(u,str) and w is not None and not isinstance(w,str) and u[0]>w[0]+1e-4: low.append((q,u[:2],w[:2],v if isinstance(v,str) else v[:2]))
    print(lab); print("lower than 0.36:",low)

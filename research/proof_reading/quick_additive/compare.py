import json,collections,numpy as np,sys
P=sys.argv[1]; C=collections.Counter(); T=collections.defaultdict(lambda:[0,0]); bad=[]
for i in(0,1):
    A=[json.loads(l) for l in open(f"{P}/ah0.{i}")]; B=[json.loads(l) for l in open(f"{P}/ah1.{i}")]
    for a,b in zip(A,B):
        if "fit" in a: C["fit",a["fit"]]+=1; assert a==b; continue
        if a["par"]!=b["par"] or a["ll"]!=b["ll"]: bad.append(("FIT",a["k"]))
        for q in("mean","sf","df","hf","q","co","p0","up"):
            u,v=a[q],b[q]; T[q][0]+=u[2]; T[q][1]+=v[2]
            if type(u[0])!=type(v[0]) or isinstance(u[0],str): C["str",u[0]==v[0]]+=1; (u[0]!=v[0]) and bad.append((i,a["k"],q,u,v)); continue
            x,y=np.array(u[0]).reshape(-1,2 if q!="up" else 1),np.array(v[0]).reshape(-1,2 if q!="up" else 1); w=np.ptp(x,axis=1,keepdims=True) if q!="up" else np.abs(x); w=np.where(np.isfinite(w)&(w>0),w,1)
            with np.errstate(all="ignore"): d=np.where((x==y)|(np.isnan(x)&np.isnan(y)),0,np.abs(x-y)/w)
            m=np.max(np.where(np.isnan(d),9,d)); C[q,"<1e-8" if m<1e-8 else "<1e-6" if m<1e-6 else "MORE"]+=1
            if m>=1e-6: bad.append((i,a["k"],a["name"],a["n"],a["a"],a["kw"],q,"base",u[0],"new",v[0],u[1],v[1]))
            if u[1]!=v[1]: C["warnings differ"]+=1; bad.append(("W",i,a["k"],a["name"],a["a"],q,u,v))
for z in sorted(C.items(),key=str): print(z)
print({q:(round(a,1),round(b,1)) for q,(a,b) in T.items()}); print(len(bad)); [print(str(z)[:700]) for z in bad[:25]]

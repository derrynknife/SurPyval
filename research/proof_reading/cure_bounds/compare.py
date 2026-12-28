import json,collections,numpy as np,sys
P=""; C=collections.Counter(); T=[0,0]
for i in sys.argv[1:]:
    A,B=([json.loads(l) for l in open(P+f"{t}.n{i}")] for t in("cu0","cu1")); print(len(A),len(B))
    for a,b in zip(A,B):
        if "fit" in a: C[a["fit"]]+=1; continue
        assert a["par"]==b["par"],a["k"]
        th=max(v for q,v in a["par"].items() if q=="theta"); C["fits theta>30" if th>30 else "fits"]+=1
        for q in a["A"]:
            u,v=a["A"][q],b["A"][q]; T[0]+=u[2]; T[1]+=v[2]
            if u[:2]==v[:2]: C[q in("mean","wmean","sf","mtrue") and q or "par","same"]+=1; continue
            if isinstance(u[0],str) or isinstance(v[0],str): print("STR",i,a["k"],q,u,v); continue
            x,y=np.array(u[0]),np.array(v[0]); near=np.allclose(x,y,rtol=1e-5,equal_nan=True)
            if near and u[1]==v[1]: C["near"]+=1; continue
            if q in("mean","wmean"): C[q,"changed to",str(set(y.tolist()))]+=1; continue
            w=lambda t:"narrower" if t else "wider"; C["par differs"]+=1; print(i,a["k"],a["d"],a["n"],a["cv"],"uz",a["uz"],a["off"],"ut",a["ut"],a["a"],a["kw"],q,"at",a["par"][q],"theta",round(th,3),"\n    base",u,"\n    new ",v)
for z in sorted(C.items(),key=str): print(z)
print("seconds",T)

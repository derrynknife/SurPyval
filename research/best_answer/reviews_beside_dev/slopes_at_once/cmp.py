import json,glob,sys,re,numpy as np
L=lambda t:{(d:=json.loads(s))["j"]:d for f in glob.glob(f"sa/{t}.*.jl") for s in open(f)}
a,b=L(sys.argv[1]),L(sys.argv[2]); K=[k for k in a if k in b]; n=mv=0; big=[]; ta=tb=0; slow=[]
for k in K:
    x,y=a[k],b[k]
    if x.get("fit")!=y.get("fit") or x.get("p")!=y.get("p"): print("FIT",k,x["nm"],x.get("fit"),y.get("fit"),x.get("p"),y.get("p"))
    if "v" not in x or "v" not in y: continue
    w=[re.sub(r"\d[\d.e+-]*","#",q) for q in x["w"]],[re.sub(r"\d[\d.e+-]*","#",q) for q in y["w"]]
    if w[0]!=w[1]: print("WARN",k,x["nm"],x["kind"],x["m"],set(w[0])^set(w[1]))
    for q in x["v"]:
        p,s=x["v"][q],y["v"][q]; ta+=x["t"][q]; tb+=y["t"][q]
        if x["t"][q]>1.5*y["t"][q]+.5: slow.append((k,q,x["nm"],x["kind"],x["t"][q],y["t"][q]))
        if isinstance(p,str) or isinstance(s,str):
            if p!=s: print("ERR",k,q,x["nm"],x["kind"],p,s)
            continue
        for u,v in zip(p,s):
            n+=1
            if u==v or (np.isnan(u) and np.isnan(v)): continue
            mv+=1; e=abs(u-v)/abs(v) if v else 9; big.append((e,k,q,x["nm"],x["kind"],x["m"],p,s))
big.sort(key=lambda q:-q[0]); print(len(K),"sets",n,"ends; moved",mv,"time",round(ta),"before",round(tb),"slower",slow); [print(q) for q in big[:8]]

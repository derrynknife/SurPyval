import sys,json,glob,re,numpy as np
L=lambda t:{(d:=json.loads(s))["j"]:d for f in glob.glob(f"rs/{t}.*.jl") for s in open(f)}
num=lambda s:re.sub(r"\d[\d.e+-]*","#",s); a,b=[{(d:=json.loads(s))["j"]:d for s in open(q)} for q in sys.argv[1:3]]; K=sorted(k for k in a if k in b); n=0; mv=[]; ta=tb=0; sl=[]; edge=0
for k in K:
    x,y=a[k],b[k]
    if x.get("fit")!=y.get("fit") or x.get("p")!=y.get("p"): print("FIT",k,x,y)
    if "v" not in x: continue
    sa,sb=sum(x["t"].values()),sum(y["t"].values()); ta+=sa; tb+=sb; edge+=min(abs(x["p"][0]),abs(x["p"][0]-1))<1e-6
    if sa>1.3*sb+.5: sl.append((k,x["D"],sa,sb))
    if [num(s) for s in x["w"]]!=[num(s) for s in y["w"]]: print("WARN",k,x["D"],x["kw"],x["p"],"new",[s[:200] for s in x["w"] if num(s) not in map(num,y["w"])],"old",[s[:200] for s in y["w"] if num(s) not in map(num,x["w"])],x["v"],y["v"])
    for q in x["v"]:
        p,s=x["v"][q],y["v"][q]
        if isinstance(p,str) or isinstance(s,str):
            if p!=s: print("ERR",k,q,p,s)
            continue
        side=[-1,1] if x["bd"]=="two-sided" else [-1 if x["bd"]=="lower" else 1]
        for d,u,v in zip(side,p,s):
            n+=1
            if u==v or (np.isnan(u) and np.isnan(v)): continue
            e=d*(u-v)/abs(v) if v else 9*d; mv.append((e if np.isfinite(e) else 9,k,x["D"],q,u,v,x["p"]))
mv.sort(key=lambda t:-abs(t[0])); print(len(K),"fits,",edge,"with the repair at 0 or 1;",n,"ends; time",round(ta),"before",round(tb),"slower",sl); print("over 1e-9:",sum(abs(m[0])>1e-9 for m in mv)); [print("  %.1e"%m[0],*m[1:]) for m in mv[:12]]

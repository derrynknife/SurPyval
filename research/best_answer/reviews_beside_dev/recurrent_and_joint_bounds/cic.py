import json,glob,numpy as np; from scipy.stats import norm
A={json.dumps((d:=json.loads(s))["key"]):d for s in open("rb/deg_rbb.jl")}; B={json.dumps((d:=json.loads(s))["key"]):d for f in glob.glob("rb/deg_ic.*.jl") for s in open(f)}
K=[k for k in A if k in B]; n=0; out=[]
for k in K:
    a,b=A[k],B[k]
    if isinstance(a["v"],str) or isinstance(b["v"],str):
        if a["v"]!=b["v"]: print("ERR",k,a["v"],b["v"])
        continue
    if a["w"]!=b["w"]: print("WARN",k,a["w"],b["w"],a["v"],b["v"])
    j=json.loads(k)[0]; bd=("two-sided","two-sided","lower","upper")[(j//4)%4]; w=[-1,1] if bd=="two-sided" else [-1 if bd=="lower" else 1]
    for s,x,y in zip(w,norm.ppf(a["v"]),norm.ppf(b["v"])):
        n+=1; d=0. if x==y else s*(y-x); out.append((float(d),k,s,float(x),float(y),b['t']))
out.sort(key=lambda q:q[0]); print(len(K),n,"ends; time",sum(A[k]["t"] for k in K),"->",sum(B[k]["t"] for k in K)); print("inward of dev"); [print(o) for o in out[:5]]; print("outward"); [print(o) for o in out[-8:]]; print([(k,A[k]["t"],B[k]["t"]) for k in K if B[k]["t"]>2*A[k]["t"]+1])

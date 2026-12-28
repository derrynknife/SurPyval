import json,sys,numpy as np; from scipy.stats import norm
def L(f):
    o={}
    for s in open(f):
        d=json.loads(s); o[json.dumps(d["key"])]=d
    return o
k=sys.argv[1]; A,B=L(f"rb/{k}_rbb.jl"),L(f"rb/{k}_rb.jl"); I=[i for i in A if i in B]; m=0; out=[]; up=0
for i in I:
    a,b=A[i],B[i]
    if isinstance(a["v"],str) or isinstance(b["v"],str):
        if a["v"]!=b["v"]: print("ERR",i,a["v"],b["v"]); 
        continue
    x,y=np.array(a["v"]),np.array(b["v"])
    if k=="deg": x,y=norm.ppf(x),norm.ppf(y); d=np.where(x==y,0,np.abs(x-y))
    else: d=np.where((x==y)|(np.isnan(x)&np.isnan(y)),0,np.abs(x-y)/np.maximum(1e-12,np.abs(x)))
    d=np.nan_to_num(d,nan=9.); m=max(m,d.max(initial=0)); 
    if d.max(initial=0)>(7e-8 if k=="deg" else 1e-9): out.append((float(d.max()),i,a["v"],b["v"],(y-x).tolist(),a["t"],b["t"]))
    if a["w"]!=b["w"]: print("WARN",i,"old",a["w"],"new",b["w"])
print(k,len(I),"compared; largest move",m,"; time",round(sum(A[i]["t"] for i in I),1),"->",round(sum(B[i]["t"] for i in I),1),"; slower:",[(i[:60],A[i]["t"],B[i]["t"]) for i in I if B[i]["t"]>1.5*A[i]["t"]+.3]); out.sort(reverse=True); [print("  ",o) for o in out[:14]]; print(len(out))

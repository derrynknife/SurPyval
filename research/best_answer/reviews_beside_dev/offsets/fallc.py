import json,glob,sys,collections,warnings,numpy as np,surpyval as sp
sys.argv=["x","/dev/null","0","0","1"]; sys.path.insert(0,"parts"); from fall import data
A,B=[{r["i"]:r for f in glob.glob(f"parts/fall_{t}_?.jsonl") for r in map(json.loads,open(f))} for t in("dv6","fa")]; K=sorted(A.keys()&B.keys()); C=collections.Counter(); print(len(K),"seconds",round(sum(A[k]["t"] for k in K)),round(sum(B[k]["t"] for k in K)),"slowest pair",max((B[k]["t"]-A[k]["t"],k) for k in K))
def prof(i,g):
    nm,how,x,c,n,fx,s=data(i); f0=x[c==0].min(); w=np.ptp(x); r=(f0-g)/w; o=[]
    for q in(.003,.01,.03,.1,.3,1,3,10,100,1000):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: o.append((q,float(getattr(sp,nm).fit(x,c=c,n=n,how=how,offset=True,fixed={**fx,"gamma":float(f0-q*r*w)}).res.fun)))
            except Exception as e: o.append((q,None))
    return o
for k in K:
    a,b=A[k],B[k]
    if a.get("p")!=b.get("p") or a.get("f")!=b.get("f") or a.get("mx")!=b.get("mx") or a.get("ex")!=b.get("ex"): C["ANSWER CHANGED"]+=1; print("changed",k,a,b)
    new=[w for w in b["w"] if w not in a["w"]]; gone=[w for w in a["w"] if w not in b["w"]]
    if gone: C["warning gone"]+=1; print("gone",k,gone,new)
    far=b.get("r",0)>100; C[b["how"],"far" if far else "near","told new" if new else "told on dev" if b["w"] else "silent"]+=1
    if new or (far and not b["w"]): p=prof(k,b["g"]); print("NEW" if new else "SILENT",k,b["nm"],b["how"],b["s"],b["fx"],"m",b["m"],"r %.3g"%b["r"],b["mx"],b["ex"],"f",b["f"],[(q,None if v is None else float("%.2g"%(v-b["f"]))) for q,v in p])
[print(*a) for a in sorted(C.items(),key=str)]

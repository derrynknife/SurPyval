import json,glob,sys,numpy as np
S="/tmp/claude-0/s/702363252888/scratchpad/cmp/"
tot={};ratio=[];up=[]
for f in sorted(glob.glob(S+"dev_*.json")):
    a=[json.loads(l) for l in open(f)]; b=[json.loads(l) for l in open(f.replace("dev_","new_"))]
    for x,y in zip(a,b):
        assert x["name"]==y["name"]; kind=" ".join(x["name"].split()[2:]).replace("late ","").replace("th","")
        if "error" in x or "error" in y:
            key="both refuse" if "error" in x and "error" in y else ("NEW REFUSAL" if "error" in y else "refusal gone")
            tot[key]=tot.get(key,0)+1
            if key!="both refuse": print(key,"|",x["name"],"| dev:",x.get("max",x.get("say")),x.get("ll"),str(x.get("p"))[:90],"| new:",y.get("say",y.get("max")))
            continue
        d=y["ll"]-x["ll"]; p,q=np.array(x["p"]),np.array(y["p"])
        move=np.nanmax(np.abs(p-q)/(1e-6+np.abs(p))) if p.size and p.size==q.size else np.nan
        ratio.append((y["time"]/x["time"],y["time"]-x["time"],x["name"]))
        k=(x["max"],"->",y["max"]); tot[k]=tot.get(k,0)+1
        if d<-1e-7: print("LOWER",x["name"],d,x["max"],y["max"],p,q)
        elif d>1e-6: up.append((d,x["name"],x["max"],y["max"]))
        elif move>1e-3: tot["moved, same height"]=tot.get("moved, same height",0)+1; print("moved",x["name"],"%.1e"%d,"%.1e"%move)
        bad=("no finite maximum","unverified")
        if x["max"] not in bad and y["max"] in bad: print("WORSE WORD",x["name"],x["max"],y["max"])
for k,v in tot.items(): print(v,k)
print("higher:",len(up)); [print("  ",u) for u in sorted(up,reverse=True)[:25]]
r=np.array([x[0] for x in ratio]); print(len(r),"fits; time new/dev median %.2f, 90th %.2f, most %.1f"%(np.median(r),np.quantile(r,.9),r.max())); print(sorted(ratio,key=lambda x:-x[1])[:6])

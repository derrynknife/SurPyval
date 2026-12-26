import json,glob,sys,collections,numpy as np
L=lambda p:{(r["s"],r["name"]):r for f in glob.glob(p+"_*.jsonl") for r in map(json.loads,open(f))}
A,B=L(sys.argv[1]),L(sys.argv[2]); C=collections.Counter(); sec=collections.defaultdict(lambda:[0,0])
def far(u,v):
    if u is None or v is None or isinstance(u,(str,dict)): return 0
    u,v=np.array(u,float),np.array(v,float)
    if u.shape!=v.shape: return 9
    if (np.isnan(u)!=np.isnan(v)).any(): return 8
    with np.errstate(all="ignore"): d=np.abs(u-v)/(1e-6+np.abs(u))
    d=np.where(u==v,0,d); return float(np.nanmax(np.nan_to_num(d,nan=0,posinf=7),initial=0))
for k in sorted(A.keys()&B.keys()):
    a,b=A[k],B[k]; g1=a["G"]==1
    if a["fit"]["e"] or b["fit"]["e"]:
        C["fit errors equal" if a["fit"]["e"]==b["fit"]["e"] else "fit error differs"]+=1
        if a["fit"]["e"]!=b["fit"]["e"] and not g1: print("FIT",k,a["fit"]["e"],"|",b["fit"]["e"] or b["fit"]["v"])
        if g1:
            for q in ("se","lr","wald","thlr","vcb","save"):
                if q in b and b[q]["e"]: C["G1 "+q+" "+b[q]["e"][:90]]+=1
        continue
    dll=a["fit"]["v"][0]-b["fit"]["v"][0]; moved=abs(dll)>1e-6
    C["fit higher" if dll>1e-6 else "fit LOWER" if dll<-1e-6 else "fit same"]+=1
    if moved: print("LL",k,dll,a["max"],b["max"],a["th"],b["th"])
    for q in ("se","lr","wald","thlr","vcb","rep","save"):
        if q not in a or q not in b: continue
        u,v=a[q],b[q]; sec[q][0]+=u["sec"]; sec[q][1]+=v["sec"]; C[q+" n"]+=1
        if u["e"]!=v["e"]: C[q+" error differs"]+=1; print("  E",q,k,"A",u["e"] or u["v"],"| B",v["e"] or v["v"])
        elif u["e"]: C[q+" same error"]+=1
        elif far(u["v"],v["v"])>1e-4: C[q+" differs"+(" (fit moved)" if moved else "")]+=1; (moved or print("  D",q,k,G:=a["G"],a["max"],b["max"],a["th"],"A",u["v"],"| B",v["v"]))
        if [z[:50] for z in u["w"]]!=[z[:50] for z in v["w"]] and not moved: C[q+" warnings differ"]+=1; print("  W",q,k,[z[:130] for z in u["w"]],"->",[z[:130] for z in v["w"]])
    sec["fit"][0]+=a["fit"]["sec"]; sec["fit"][1]+=b["fit"]["sec"]
for k,v in sorted(C.items()): print(v,k)
print({k:[round(z,1) for z in v] for k,v in sec.items()})

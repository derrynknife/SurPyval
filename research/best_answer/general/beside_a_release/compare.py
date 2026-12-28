import json,sys,glob,re,numpy as np
from collections import defaultdict
F=__import__("os").environ.get("F","full"); S=__import__("os").path.join(__import__("os").environ.get("RESULTS", "."), "")
def load(t): 
    d={}
    for f in glob.glob(S+f"{F}_{t}_*"):
        for l in open(f):
            try: r=json.loads(l)
            except ValueError: continue
            d[r["k"]["id"]]=r
    return d
N,O=load("msays"),load("v036"); B=defaultdict(list); both=sorted(set(N)&set(O))
def rel(a,b,size=None):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape: return np.inf
    if not a.size: return 0.
    ok=(a==b)|(np.isnan(a)&np.isnan(b)); 
    with np.errstate(all="ignore"): d=np.abs(a-b)/np.maximum(np.maximum(abs(a),abs(b)),1e-300)
    d=np.where(ok,0,np.where(np.isfinite(d),d,np.inf)); return float(d.max())
def tag(r): k=r["k"]; return f'{k["law"]} {k["how"]} {k["o"]} {k["c"]} {k["size"]} #{k["id"]}'
short=lambda s:re.sub(r"[-\d.e+]+","#",s)[:90]
for i in both:
    n,o=N[i],O[i]; g=tag(n)
    if "broken" in n or "broken" in o: B["broken"].append((g,n.get("broken"),o.get("broken"))); continue
    ne,oe=n["fit"].get("e"),o["fit"].get("e")
    if ne and oe:
        B["both refuse, same words" if short(ne)==short(oe) else "both refuse, other words"].append((g,ne[:130],oe[:130])); continue
    if ne: B["new refuses the fit"].append((g,ne[:200],o["max"],[w[:80] for w in o["fit"]["w"]])); continue
    if oe: B["new fits what was refused"].append((g,oe[:150],n["max"])); continue
    B["fitted by both"].append(g)
    a,b=(n["nll"].get("v"),o["nll"].get("v")) if "nll" in n else (n.get("obj"),o.get("obj")) if n["k"]["how"]=="MPS" else (None,None)
    d=rel(n["p"],o["p"]); high=None
    if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
        s=1. if "nll" in n else 1.
        if a>b+1e-7*max(1,abs(b)): B["OBJECTIVE WORSE"].append((g,a-b,n["p"],o["p"],n["max"],o["max"]))
        if a<b-1e-6*max(1,abs(b)): B["objective better"].append((g,b-a,n["p"],o["p"],n["max"],o["max"],[w[:60] for w in o["fit"]["w"]]))
    elif a!=b and not(a is not None and b is not None and str(a)==str(b)): B["objective nan/None in one"].append((g,a,b))
    moved=d>1e-4
    if moved: B["estimates moved >1e-4"].append((g,f"{d:.2g}",n["p"],o["p"],n["max"],o["max"], None if a is None or b is None else a-b))
    wn,wo=sorted(map(short,n["fit"]["w"])),sorted(map(short,o["fit"]["w"]))
    if wn!=wo: B["warnings of the fit"].append((g,"NEW",wn,"OLD",wo,n["max"],o["max"],f"{d:.1g}"))
    if n["max"]!=o["max"]: B[f'maximum {o["max"]} -> {n["max"]}'].append((g,))
    for f in("pred","quant","mean","se","wald","lr","boot","pcb","plr"):
        if f not in n or f not in o: continue
        x,y=n[f],o[f]
        if "e" in x or "e" in y:
            if ("e" in x)!=("e" in y): B[f"{f}: {'new fails' if 'e' in x else 'new works'}"].append((g,(x.get("e")or y.get("e"))[:160],"moved" if moved else ""))
            elif short(x["e"])!=short(y["e"]): B[f"{f}: other words"].append((g,x["e"][:120],y["e"][:120]))
            continue
        tol={"boot":5e-3,"lr":2e-3,"wald":2e-3,"se":2e-3}.get(f,1e-3)
        r=rel(x["v"],y["v"])
        if r>tol and not moved: B[f"{f} moved, estimates not"].append((g,f"{r:.2g}",x["v"],y["v"]))
        if sorted(map(short,x["w"]))!=sorted(map(short,y["w"])) and not moved: B[f"{f}: warnings differ"].append((g,[short(w)for w in x["w"]],[short(w)for w in y["w"]]))
    for f in("fit","pred","quant","mean","se","wald","lr","boot","pcb","plr"):
        if f in n and f in o and n[f]["t"]>3*o[f]["t"] and n[f]["t"]>10: B["SLOW"].append((g,f,round(n[f]["t"],1),round(o[f]["t"],1)))
print(len(both),"both;",len(N),len(O))
want=sys.argv[1] if len(sys.argv)>1 else None
for k,v in sorted(B.items()):
    if want is None: print(len(v),k)
    elif want in k:
        print("##",k,len(v))
        for z in v[:int(sys.argv[2]) if len(sys.argv)>2 else 12]: print("  ",*z)
tn={f:sum(N[i][f]["t"] for i in both if f in N[i] and f in O[i]) for f in("fit","wald","lr","boot")}; to={f:sum(O[i][f]["t"] for i in both if f in N[i] and f in O[i]) for f in("fit","wald","lr","boot")}
print("time new",{k:round(v,1) for k,v in tn.items()},"old",{k:round(v,1) for k,v in to.items()})

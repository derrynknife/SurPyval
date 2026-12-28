import json,sys,numpy as np,collections as C
L=lambda t:{(d:=json.loads(s))["i"]:d for s in open(f"parts/gam_{t}.jsonl")}
D,G,V=L("dg"),L("g3"),L("v36"); I=sorted(D.keys()&G.keys()&V.keys()); print(len(I),"in all three")
for nm,O in (("g3",G),("v36",V)):
    cnt=C.Counter(); 
    for i in I:
        d,o=D[i],O[i]
        if ("err" in d)!=("err" in o): cnt["err differs"]+=1; print(nm,i,{k:d[k] for k in("m","k","unit","kind","win","opt","w")},"| new:",d.get("err"),d.get("msg","")[:90],"| old:",o.get("err"),o.get("msg","")[:90]); continue
        if "err" in d: cnt["both refuse"]+=1; cnt["msg differs"]+=d["msg"]!=o["msg"]; continue
        tol=1e-9*max(1,abs(o["ll"])); df=d["ll"]-o["ll"]; cnt["same" if d["p"]==o["p"] else "alike"]+=1
        if df<-tol: cnt["LOWER"]+=1; print(nm,i,"lower",df,o["ll"],d["mx"],o["mx"],d["kind"],d["m"],d["k"],d["op"])
        if df>tol: cnt["higher"]+=1
        if d["mx"]!=o["mx"]: cnt["label %s->%s"%(o["mx"],d["mx"])]+=1
        if d["mx"]!=o["mx"] and str(d["mx"])!="proven": print(nm,i,"label",o["mx"],d["mx"],{k:d[k] for k in("m","k","unit","kind","win","opt","w")})
        if d["warn"]!=o["warn"]: cnt["warn differs"]+=1; print(nm,i,"warn new",d["warn"],"old",o["warn"]) if cnt["warn differs"]<12 else 0
        if d["t"]>3*o["t"]+.3: cnt["slower"]+=1; print(nm,i,"slow",d["t"],o["t"],d["m"],d["op"])
        if isinstance(d.get("se"),list) and isinstance(o.get("se"),list) and np.max(np.abs(np.array(d["se"])/np.array(o["se"])-1),initial=0)>1e-4: cnt["se"]+=1; print(nm,i,"se",d["se"],o["se"],d["p"],o["p"]) if cnt["se"]<12 else 0
        if type(d.get("se"))!=type(o.get("se")): cnt["se kind"]+=1
    print(nm,dict(cnt))
print(C.Counter((d["op"],d["opt"],d["win"],d["w"],d["kind"]) for d in D.values() if "err" not in d and "direct" in d["op"].lower()).most_common(60)); print(C.Counter(d.get("op") for d in D.values()))
print("time",*[sum(O[i]["t"] for i in I) for O in (D,G,V)])

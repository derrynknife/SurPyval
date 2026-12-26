import json,collections,numpy as np
S="./"; L=lambda f:{(r["name"],r["f"]):r for r in map(json.loads,open(S+f))}
a,b=L("dev.json"),L("new.json"); k=[x for x in a if x in b]; print(len(a),len(b),"both",len(k)); C=collections.Counter()
for x in k:
    p,q=a[x],b[x]
    if "err" in p or "err" in q:
        s=(p.get("err","fit"),q.get("err","fit")); C[s]+=1
        if s[0]!=s[1]: print("CHANGED",x,p.get("err") or (round(p["ll"],4),p["max"],round(p["theta"],4)),"->",(q.get("err"),q.get("msg","")[:230]) if "err" in q else (round(q["ll"],4),q["max"],round(q["theta"],4),[round(v,3) for v in q["p"]]))
        elif p["msg"]!=q["msg"]: C["message"]+=1; print("MSG",x,"\n   ",p["msg"][:200],"\n   ",q["msg"][:300]) if C["message"]<4 else 0
        continue
    d=q["ll"]-p["ll"]; C["lower" if d<-1e-6 else "higher" if d>1e-6 else "same"]+=1
    if abs(d)>1e-6: print("LL",x,"%.3g"%d,p["max"],p["theta"],"->",q["max"],q["theta"])
    if p["max"]!=q["max"]: C[p["max"]+" -> "+q["max"]]+=1; print("STATE",x,p["max"],"->",q["max"])
    if len(p["w"])>len(q["w"]): C["warning lost"]+=1; print("WARN",x,[w[:120] for w in p["w"]],"->",[w[:120] for w in q["w"]])
print(C); r=[b[x]["t"]/a[x]["t"] for x in k]; print("time median %.2f total %.2f"%(np.median(r),sum(b[x]["t"] for x in k)/sum(a[x]["t"] for x in k)))

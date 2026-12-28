import json,collections as C
for t in("gb","gu"):
    D=[json.loads(s) for s in open(f"rest/gu3_{t}.jsonl")]; print(t,len(D),C.Counter(d.get("mx",d.get("err")) for d in D)); o=[d for d in D if "true" in d]; bad=[d for d in o if abs(d["ll"]-d["true"])>1e-7*max(1,abs(d["true"]))]; print(" value off:",len(bad),"largest",max([abs(d["ll"]-d["true"]) for d in bad],default=0)); 
    v=[d for d in o if d["mx"]=="verified"]; print(" verified",len(v),"with a better point",[(d["i"],d["better"],d["ll"]-d["true"],d["gap"],d["kind"],d["win"]) for d in v if d.get("better",0)>1e-5][:12]); print(" all: better by >1e-4",sum(d.get("better",0)>1e-4 for d in o),"of",sum("better" in d for d in o),"slowest",max(d["t"] for d in D))
    if t=="gu": [print("  ",{k:d.get(k) for k in("i","m","kind","win","low","p","ll","true","mx","better","op")}) for d in bad[:8]]
A,B=[{(d:=json.loads(s))["i"]:d for s in open(f"rest/gu3_{t}.jsonl")} for t in("gb","gu")]
for i in A.keys()&B.keys():
    a,b=A[i],B[i]
    if "err" in a or "err" in b:
        if a.get("err")!=b.get("err"): print("err",i,a.get("err"),b.get("err"),b.get("msg"),a.get("mx"),b.get("mx"))
    elif b.get("true",0)<a.get("true",0)-1e-6: print("LOWER",i,b["true"]-a["true"],a["mx"],b["mx"],b["kind"],b["win"],a["p"],b["p"])

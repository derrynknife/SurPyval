import json,collections as C
A,B=[{((d:=json.loads(s))["i"],d["nm"]):d for s in open(f"rest/gu4_{t}.jsonl")} for t in("gb","gu")]
I=[i for i in A if i in B]; o=[i for i in I if not A[i].get("ext") and "err" not in A[i]]; z=lambda d:{k:v for k,v in d.items() if k!="t"}; print("ordinary",len(o),"differ",[i for i in o if z(A[i])!=z(B[i])])
for t,D in(("gb",A),("gu",B)):
    q=[D[i] for i in I if D[i].get("true") is not None]; print(t,len(q),"near0",sum(d["near0"] for d in q),"value off",[(d["i"],d["nm"],d["ll"]-d["true"],d["near0"],d["mx"]) for d in q if not abs(d["ll"]-d["true"])<=1e-7*max(1,abs(d["true"]))][:14]); print("  ",C.Counter(str(d.get("mx",d.get("err")))[:60] for d in D.values()),"time",sum(d.get("t",0) for d in D.values()))
both=[i for i in I if A[i].get("true") is not None and B[i].get("true") is not None]
print("true ll lower in new:",[(i,B[i]["true"]-A[i]["true"],A[i]["mx"],B[i]["mx"],A[i]["near0"],B[i]["near0"]) for i in both if B[i]["true"]<A[i]["true"]-1e-6]); print("higher",sum(B[i]["true"]>A[i]["true"]+1e-6 for i in both),"labels",C.Counter((A[i]["mx"],B[i]["mx"]) for i in both if A[i]["mx"]!=B[i]["mx"])); print("same but for near rows:",sum(z(A[i])!=z(B[i]) and not A[i]["near0"] and not B[i]["near0"] for i in both)); print("errors",[(i,A[i].get("err"),B[i].get("err")) for i in I if A[i].get("err")!=B[i].get("err")])

import json,glob,sys,collections
L=lambda p:{r["k"]:r for f in glob.glob(p+"_*.jsonl") for r in map(json.loads,open(f))}
A,B=L(sys.argv[1]),L(sys.argv[2]); C=collections.Counter()
f=lambda r: ("REF "+r["err"][:110]) if "err" in r else "ll %.4f %s th %s p %s %s"%(r["ll"],r["max"],None if not r["theta"] else round(r["theta"][0],3),[float("%.4g"%v) for v in (r["p"] or [])][:4],"W" if r["w"] else "NOWARN")
for k in sorted(A.keys()&B.keys()):
    a,b=A[k],B[k]
    if "err" in a and "err" in b: C["both refuse"]+=1; continue
    if "err" not in a and "err" not in b and abs(a["ll"]-b["ll"])<1e-6: C["same"]+=1; continue
    C["refused now, dev passed its checks" if "err" in b and a.get("max")=="not proven" else "refused now" if "err" in b else "fitted now" if "err" in a else "higher" if b["ll"]>a["ll"] else "lower"]+=1; print(b["name"].replace("\n",""),"|",f(a),"=>",f(b))
print(len(A),len(B),dict(C))

import json,sys,collections,glob
A,B=[{r["i"]:r for f in glob.glob(f"parts/{sys.argv[1]}_{t}_?.jsonl") for r in map(json.loads,open(f))} for t in("d0","of")]
C=collections.Counter(); K=[k for k in A if k in B]; ta=tb=0
for k in sorted(K):
    a,b=A[k],B[k]; ta+=a["t"]; tb+=b["t"]
    d=[q for q in("err","msg","p","mx","ex","opt2","gap","hs","th","warn") if a.get(q)!=b.get(q)]
    if b["t"]>3*a["t"]+1: print("SLOW",k,b["nm"],b["opt"],b["win"],b["m"],round(a["t"],2),round(b["t"],2))
    if d:
        C[b["opt"].split()[-1],tuple(d),a.get("mx") or a.get("err"),"->",b.get("mx") or b.get("err")]+=1
        if len(sys.argv)>2 or b["opt"] in("plain",): print(k,b["nm"],b["m"],b["kind"],b["win"],b["opt"],"w" if b["w"] else "",d,a.get("mx") or a.get("err"),"->",b.get("mx") or b.get("err"),a.get("ll"),b.get("ll"))
        if "ll" in a and "ll" in b and b["ll"]<a["ll"]-1e-6: print("LOWER",k,b["nm"],b["opt"],b["win"],a["ll"],b["ll"],a["mx"],b["mx"])
[print(*a) for a in sorted(C.items(),key=str)]; print(len(K),"compared; seconds",round(ta),round(tb))

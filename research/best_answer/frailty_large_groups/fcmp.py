import sys
import json,glob,collections
def R(t,c): return {r["s"]:r for f in glob.glob(f"{sys.argv[1]}/fsw.{t}.{c}.?") for r in map(json.loads,open(f))}
for c in "ah":
    a,b=R("flb",c),R("fl",c); C=collections.Counter(); 
    for s in a:
        x,y=a[s],b[s]; same=all(x.get(k)==y.get(k) for k in("m","p","ll","e","w")); C["same" if same else "differs"]+=1; C[x.get("m","refused")]+=1
        if not same: print(c,s,x["what"],x.get("m"),y.get("m"),x.get("p"),y.get("p"),(y.get("ll") or 0)-(x.get("ll") or 0),x["w"]==y["w"],y["w"])
    print(c,C,"time",sum(r["t"] for r in a.values()),sum(r["t"] for r in b.values()))

"""What claims.py found, against what was claimed."""
import json,glob,collections
R=[json.loads(l) for f in glob.glob("o.*") for l in open(f)]; C=collections.Counter()
for o in R:
    C["exists",o["exists"],o["th"],"check",o.get("check"),"fit",o["fit"]]+=1; k=o.get("caps")
    if abs(o.get("same",0))>1e-7: print("LIKELIHOODS DIFFER",o)
    if not k: continue
    v=[u[1] for u in k]
    if "ll" in o:
        up=max(v)-o["ll"]
        if up>1e-6: print("HIGHER THAN THE FIT",o)
        if max(v)<o["ll"]-1e-6: print("search short of the fit",o)
    if o["exists"] is True and "ll" not in o: print("TRUE, NOT FITTED",o["s"],o["pair"],o["th"],o["fit"],k)
    if o["exists"] is False:
        rise=[b-a for a,b in zip(v,v[1:])]; edge=[any(abs(b/u[0]-1)<.01 or abs(b*u[0]-1)<.01 for b in u[2]) for u in k]
        C["none: rises",all(x>0 for x in rise),"at the cap",all(edge)]+=1
        if not all(x>0 for x in rise) or not all(edge): print("NONE?",o["s"],o["pair"],o["th"],k)
print(len(R)); [print(n,k) for k,n in sorted(C.items(),key=str)]

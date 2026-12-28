import json,glob,sys,numpy as np
R=[json.loads(l) for f in glob.glob(sys.argv[1]) for l in open(f)]
print(len(R),"second searches; the rules differ in",sum(r["old"]!=r["new"] for r in R),"; lower by most",min(r["d"] for r in R),"heights",min(r["h"] for r in R),max(r["h"] for r in R))
print("lower but refused by the new rule:",sum(r["d"]<0 and not r["new"] for r in R))
for r in R:
    a,b=np.array(r["first"]),np.array(r["second"]); q=np.max(np.abs(np.log(a/b)))
    if r["old"]!=r["new"] or not .2<r["curv"][0]<=r["curv"][1]<5: print("DIFF" if r["old"]!=r["new"] else "    ",r["t"].split("::")[-1][:70],"h %.4g d %.2g spread ratio %.3g curvature in the second's units"%(r["h"],r["d"],np.exp(q)),np.round(r["curv"],3))

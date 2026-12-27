import json,re
L=lambda w:{(x["s"]):x for i in(0,1) for x in map(json.loads,open(f"../wt/ex_{w}_{i}"))}
b=L("sw"); br={z["s"]:z for i in range(4) for z in map(json.loads,open(f"../wt/br_{i}"))}
for s,q in b.items():
    if q["lab"]=="local maximum": g=br[s]["best"]-q["ll"]; t=" ".join(q["w"]); n=re.search(r"([\d.e-]+) higher",t); print(s,q["m"],"best above by %.4g"%g,"said",n and n[1],"" if g>1e-6 else "<== FALSE",t[:60] if not n else "")

import json,sys,numpy as np
a,b=(json.load(open(f)) for f in sys.argv[1:3]); low=[]
for k in a:
    p,q=a[k],b[k]
    if "err" in p or "err" in q: 
        if p!=q: print(k,p,q)
        continue
    if q["max"] in ("verified","not proven"): low.append((q["width"],k))
    if p["ll"]<q["ll"]-1e-7 or p["ll"]>q["ll"]+1e-6 or p["max"]!=q["max"] and "local maximum" in (p["max"],) : print(k,"z",round(p["z"]),"| new",p["max"],"%.4f"%p["ll"],np.array(p["p"]).round(6),"width %.3g"%p["width"],"| dev",q["max"],"%.4f"%q["ll"],np.array(q["p"]).round(4),"width %.3g"%q["width"],p["said"])
low.sort(); print("narrowest of dev's peaks",[(round(w,4),k) for w,k in low[:12]],len(a))

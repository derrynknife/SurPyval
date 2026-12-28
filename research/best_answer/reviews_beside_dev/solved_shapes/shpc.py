import sys,json,collections as C,numpy as np
D=[json.loads(s) for f in sys.argv[1:] for s in open(f)]; c=C.Counter(); se=[]
for d in D:
    m,s=d.get("m"),d.get("s"); c[d["nm"][:2],(m or {}).get("mx",(d["err"] or "")[:40]),(m or {}).get("op") if (m or {}).get("op")=="direct" else "searched" if m else "",(s or {}).get("mx",(d["err2"] or "")[:40])]+=1; bad=[]
    if not m:
        if s: bad.append("REFUSED "+d["err"])
    else:
        e=1e-9*max(1,abs(m["ll"]))
        if m["v"] is not None and abs(m["v"]-m["ll"])>3*e: bad.append("VALUE OFF %g"%(m["ll"]-m["v"]))
        best=max(d["top"] if d["top"] is not None else -9e99,s["ll"] if s else -9e99)
        if m["mx"]=="verified" and best>m["ll"]+1e-6+3*e: bad.append("VERIFIED BUT HIGHER %g"%(best-m["ll"]))
        if s and s["ll"]>m["ll"]+1e-6+e: bad.append("WORSE THAN PLAIN %g"%(m["ll"]-s["ll"]))
        if m["mx"]!="verified" and s and s["mx"]=="verified": bad.append("plain verified, solved "+m["mx"])
        if d["t"]>10: bad.append("SLOW %.1f"%d["t"])
        if m["mx"]=="verified" and s and s["mx"]=="verified" and m["se"] and s["se"] and max(abs(np.array(m["se"])/np.array(s["se"])-1))>.02: bad.append("se %s %s"%(m["se"],s["se"]))
        if m["mx"]=="verified" and m["se"] is None: bad.append("no se")
    if bad: print(d["i"],d["nm"],d["rows"],d["kind"],d["law"],d["unit"],bad,m and (m["p"],m["mx"],m["ll"]),"plain",s and (s["p"],s["mx"],s["ll"]),"top",d["top"],d["at"],"\n    ",d["warn"][:2])
print(len(D)); [print(v,k) for k,v in c.most_common()]; print("time",np.percentile([d["t"] for d in D],[50,90,100]).round(2),"plain",np.percentile([d["t2"] for d in D],[50,90,100]).round(2))

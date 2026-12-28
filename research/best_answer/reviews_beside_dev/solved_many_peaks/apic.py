import sys,json,collections as C,numpy as np
D=[json.loads(s) for f in sys.argv[1:] for s in open(f)]; print(len(D)); c=C.Counter()
for d in D:
    m,s=d.get("m"),d.get("s"); c[(m or {}).get("mx",(d["err"] or "")[:60]),(m or {}).get("op"),(s or {}).get("mx",(d["err2"] or "")[:45])]+=1
    if not m: 
        if s and s["mx"]=="verified": print("REFUSED but the fit is verified",d["i"],d["law"],d["use"],d["win"],d["err"][:150])
        continue
    e=1e-9*max(1,abs(m["v"] or 0)); bad=[]
    if m["v"] is not None and abs(m["ll"]-m["v"])>3*e: bad.append("VALUE OFF %g"%(m["ll"]-m["v"]))
    if m["mx"]=="verified":
        if d["top"]>m["v"]+1.1e-6+e: bad.append("VERIFIED, HIGHER BY %g"%(d["top"]-m["v"]))
        if s and s["v"] and s["v"]>m["v"]+1.1e-6+e: bad.append("VERIFIED, SEARCH HIGHER %g"%(s["v"]-m["v"]))
        if m["gap"] is None or not m["gap"]<=1e-6: bad.append("gap %s"%m["gap"])
        if s and s["mx"] in("no finite maximum",): bad.append("search says none")
    elif d["top"]>(m["v"] or -9e9)+1e-6+e and not d["edge"]: bad.append("%s, higher by %g"%(m["mx"],d["top"]-(m["v"] or -9e9)))
    if m["mx"]!="verified" and s and s["mx"]=="verified": bad.append("search verified, solved "+m["mx"])
    if m["mx"]!=(s or {}).get("mx") and m["mx"]!="verified": bad.append("label unlike the search")
    if s and m["ll"]<s["ll"]-1e-6-e: bad.append("WORSE THAN THE SEARCH %g"%(m["ll"]-s["ll"]))
    if d["t"]>10: bad.append("SLOW %.1f"%d["t"])
    if bad: print(d["i"],d["law"],d["rows"],d["use"],d["win"],d["unit"],bad,"solved",m["p"],m["v"],"top",d["top"],d["edge"],"fit",s and (s["mx"],s["v"]),d["warn"][:1] if m["mx"]!="verified" else "")
for k,v in c.most_common(): print(v,k)
q=[d["t"] for d in D if d.get("m") and d["m"]["op"]=="direct"]; print("time",np.percentile(q,[50,90,100]).round(2),"default",np.percentile([d["t2"] for d in D],[50,90,100]).round(2))

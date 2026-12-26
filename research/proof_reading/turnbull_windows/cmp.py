import collections
import pickle

import numpy as np
D=pickle.load(open("dev0","rb")); N=pickle.load(open("new0","rb")); data=pickle.load(open("data.pkl","rb"))[0]
C=collections.defaultdict(collections.Counter); low=[]; slow=[]; 
for i,(a,b) in enumerate(zip(D,N)):
    for e in ("Kaplan-Meier","Fleming-Harrington"):
        p,q=a[e],b[e]; k=(a["kind"],e[:2]); c=C[k]
        if "err" in p or "err" in q: c["err "+("same" if p.get("err")==q.get("err") else "DIFFER")]+=1; low+= [] if p.get("err")==q.get("err") else [(i,k,p.get("err"),q.get("err"))]; continue
        dl=q["ll"]-p["ll"]; ok=np.isfinite(p["ll"]) or np.isfinite(q["ll"])
        c["same" if p["R"].shape==q["R"].shape and np.allclose(p["R"],q["R"],atol=1e-6,equal_nan=True) else "moved"]+=1
        if ok and not dl>=-1e-7: low.append((i,k,p["ll"],q["ll"],q["max"],q["npmle"]))
        c["max "+str(q["max"])]+=1; c["warn+"]+=len(q["w"])>len(p["w"]); c["t+%"]=max(c["t+%"],round(q["t"]-p["t"],2))
        if p["npmle"]!=q["npmle"]: c[f"{p['npmle']}->{q['npmle']}"]+=1
        if "check" in q and e[0]=="K":
            s=q["check"]; c["chk "+s[0]]+=1; slow.append((s[4],i,k[0],s[0],len(data[i][1]["c"])))
            if s[6] is False: print("MODEL MOVED",i)
            if s[0]=="beaten" and not abs(s[5]-q["ll"]-s[1])<1e-5*(1+abs(q["ll"])): print("params not by",i,k,s[1],s[5],q["ll"])
            if s[7]: print("check warns",i,k,s[7])
print(len(N))
for k,c in C.items(): print(k,{a:b for a,b in c.items() if b})
print("LOWER/ERR",len(low)); [print(*x) for x in low[:15]]
slow.sort(reverse=True); print("slow",slow[:12]); print("median",np.median([s[0] for s in slow]))

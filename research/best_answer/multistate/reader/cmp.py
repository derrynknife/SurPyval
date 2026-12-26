import json,glob,sys
import numpy as np
from collections import Counter
def rd(w,v):
    o={}
    for f in glob.glob(f"r.{w}.{v}.*"):
        for l in open(f):
            if l.startswith("{"): d=json.loads(l); o[(d["name"],d["seed"])]=d
    return o
ok=("verified","not proven")
for w in sys.argv[1:] or ("cr","panel","ppanel"):
    A,B=rd(w,"dev"),rd(w,"ms"); n=Counter(); out=[]; tm=[]
    for k in sorted(A.keys()&B.keys()):
        a,b=A[k],B[k]; n["both"]+=1; n[a["max"][:28]+" -> "+b["max"][:28]]+=1
        if a["max"]=="SLOW" or b["max"]=="SLOW":
            if a["max"]!=b["max"]: out.append(("SLOW",k,a["max"],b["max"]))
            continue
        ra,rb=a["max"].startswith("RAISES"),b["max"].startswith("RAISES")
        if ra!=rb: out.append(("REFUSED NOW" if rb else "FITTED NOW",k,a["shape"],a["max"],b["max"],(b if rb else a).get("msg","")[:150],np.round((a if rb else b)["p"],3).tolist()[:8],(b.get("ex"),b.get("th","")[-14:])));continue
        if ra: continue
        tm.append((b["t"],a["t"])); g=a["nll"]-b["nll"]
        if g<-1e-5: out.append(("LOWER",k,a["shape"],a["max"],b["max"],round(g,6),np.round(a["p"],3).tolist()[:8],np.round(b["p"],3).tolist()[:8],b["warn"][:1]))
        elif g>1e-5: out.append(("HIGHER",k,a["shape"],a["max"],b["max"],round(g,6),np.round(a["p"],3).tolist()[:8],np.round(b["p"],3).tolist()[:8],b["warn"][:1]))
        if a["max"] not in ok and b["max"] in ok: out.append(("PASSES NOW",k,a["max"],b["max"],b.get("ex"),np.round(b["p"],3).tolist()[:8],a["warn"][:1],b["warn"][:1]))
        if a["max"] in ok and b["max"] not in ok: out.append(("PASSED ON DEV",k,a["max"],b["max"],b.get("ex"),np.round(b["p"],3).tolist()[:8],b["warn"][:1]))
        if a["warn"] and not b["warn"] and a["max"] in ok: out.append(("WARNING LOST",k,a["max"],b["max"],a["warn"][:1]))
        if b.get("ex")=="False" and b["max"] in ok: out.append(("SILENT, NO BEST",k,b["max"],b["th"],b["why"][:80],np.round(b["p"],3).tolist()[:6],b["warn"][:1]))
        if str(b.get("ex")).startswith("FAILS"): out.append(("FAILS",k,b["ex"]))
    t=np.array(tm); print("\n##",w,"both",n["both"],"time ratio total %.2f median %.2f"%(t[:,0].sum()/t[:,1].sum(),np.median(t[:,0]/t[:,1])))
    for k,v in n.items():
        if k!="both": print("   ",v,k)
    for o in sorted(out,key=lambda o:o[0]): print("  ",*o)

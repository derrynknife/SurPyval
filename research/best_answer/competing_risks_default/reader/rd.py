import sys,json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from collections import Counter
C=Counter(); ex={}
for s,(o,d) in enumerate(json.load(open(sys.argv[1]))):
    if "ERR" in o or not isinstance(d,dict): C["skipped"]+=1; continue
    for drop in (False,True):
        dd=dict(d); 
        if drop: 
            if "method" not in dd: C["no method key"]+=1; continue
            dd.pop("method")
        try: m=sp.from_dict(dd)
        except Exception as e: C["cannot read",type(e).__name__,str(e)[:80]]+=1; continue
        q=np.array(o["q"]); C["how",drop,d.get("method"),getattr(m,"how",None)]+=1
        if drop: continue
        for k in o:
            f,_,ev=k.partition("|"); ev=None if ev=="None" else ev
            if f in("sf","ff","Hf","hf","cif","iif","df") and not isinstance(o[k],str):
                try: v=np.asarray(getattr(m,f)(q,event=ev) if f not in("cif","iif") else getattr(m,f)(q,ev),float).tolist()
                except Exception as e: v="ERR "+str(e)[:80]
                same=not isinstance(v,str) and np.allclose(v,np.array(o[k],float),rtol=1e-14,atol=1e-15,equal_nan=True); C[f,"same" if same else "OTHER"]+=1
                if not same: ex.setdefault(f,(s,str(o[k])[:120],str(v)[:120]))
for x in C.items(): print("  ",*x)
print(ex)

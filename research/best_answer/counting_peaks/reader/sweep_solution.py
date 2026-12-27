import sys, warnings, json, traceback, collections
warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.tests.conformance.registry import CASES
part,parts=int(sys.argv[1]),int(sys.argv[2])
seen=collections.Counter(); prints={}
def look(tag,m):
    s=m.solution; out={}
    for k in ("status","gap","exists","measure","optima","n_optima"):
        try: out[k]=getattr(s,k)
        except Exception as e: out[k]=f"!!{type(e).__name__}: {str(e)[:90]}"
    for k in ("count_optima","__repr__","compare","check"):
        if k=="check": continue
        try: out[k]=str(getattr(s,k)()) if k!="compare" else getattr(s,k)().shape
        except sp.utils.errors.NotAvailable as e: out[k]="NA: "+str(e)[:160]
        except Exception as e: out[k]=f"!!{type(e).__name__}: {str(e)[:120]}"
    has=hasattr(m,"maximum")
    if has and out["status"]!=m.maximum: out["!!status"]=(out["status"],m.maximum)
    if out["optima"] and not isinstance(out["optima"],str) and out["n_optima"] is not None and len(out["optima"])!=out["n_optima"]: out["!!n"]=(len(out["optima"]),out["n_optima"])
    bad={k:v for k,v in out.items() if str(v).startswith("!!") or k.startswith("!!")}
    if bad: print("BAD",tag,type(m).__name__,has,bad,flush=True)
    key=(out["measure"],out["status"],out["exists"],out["n_optima"])
    seen[key]+=1; prints.setdefault((type(m).__name__,)+key,(tag,out["__repr__"]))
for i,c in enumerate(CASES):
    if i%parts!=part: continue
    tag=str(getattr(c,"id",getattr(c,"name",i)))
    try: m=c.fit(c.data())
    except Exception as e: print("nofit",tag,type(e).__name__,str(e)[:80]); continue
    try: look(tag,m)
    except Exception as e: print("CRASH",tag,type(m).__name__,type(e).__name__,str(e)[:150],flush=True); continue
    try:
        b=type(m).from_dict(json.loads(json.dumps(m.to_dict())))
        r1,r2=repr(m.solution),repr(b.solution)
        if r1!=r2: print("SAVED differs",tag,"\n",r1,"\n",r2,flush=True)
    except Exception as e: print("nosave",tag,type(m).__name__,type(e).__name__,str(e)[:80])
print("=== ",dict(seen))
for k,(t,r) in prints.items(): print("---",k,t); print(r)

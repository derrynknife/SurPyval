"""Every fitter the package makes: the old question against the new one."""
import inspect, warnings, pkgutil, importlib
import numpy as np, surpyval as sp
from surpyval.utils.silent_rows import silent_rows,_start_of
from surpyval.utils.aliases import is_own
warnings.simplefilter("ignore")
def old(dist):
    k=type(dist).__mro__
    return k[0].__module__.startswith("surpyval.") and not any(c.__name__=="CustomDistribution" for c in k)
seen={}
for info in pkgutil.walk_packages(sp.__path__,"surpyval."):
    if ".tests" in info.name or info.name.endswith("__main__"): continue
    try: m=importlib.import_module(info.name)
    except Exception as e: print("skip",info.name,type(e).__name__); continue
    for k,v in vars(m).items():
        if inspect.isclass(v) or inspect.ismodule(v) or inspect.isfunction(v): continue
        if type(v).__module__.startswith("surpyval") and (hasattr(v,"fit") or hasattr(v,"Hf")): seen[id(v)]=(k,v)
laws=[(k,v) for k,v in seen.values()]
base=[(k,v) for k,v in laws if hasattr(v,"support") and not hasattr(v,"dist")]
def tryadd(n,f):
    try: laws.append((n,f()))
    except Exception as e: miss.append((n,type(e).__name__,str(e)[:60]))
miss=[]
for k,v in base:
    for w in ("PH","AFT","PO","AH","AL","Distributional","Discretize","PromotionTime","ExcessHazard"):
        F=getattr(sp,w,None)
        if F is None: continue
        if w=="AL":
            for lm in ("Linear","Power","Exponential"): tryadd(f"{w}({k},{lm})",lambda:F(v,getattr(sp.life_models,lm)))
        else: tryadd(f"{w}({k})",lambda:F(v))
for k,v in base:
    for w in ("PH","AFT","PO","AH"):
        for u in ("Discretize","PromotionTime"):
            tryadd(f"{w}({u}({k}))",lambda:getattr(sp,w)(getattr(sp,u)(v)))
diff=[]; reach=0
for k,v in laws:
    law=getattr(v,"dist",v)
    a,b=old(law),is_own(v)
    reach+=1
    if a!=b: diff.append((k,type(v).__module__,a,b,type(law).__name__,type(getattr(v,"latency",None)).__name__))
print("fitters",reach,"made failing",len(miss)); print(miss[:12])
print("different",len(diff)); [print(d) for d in diff[:60]]

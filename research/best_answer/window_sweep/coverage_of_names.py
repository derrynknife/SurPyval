import inspect, importlib, pkgutil, surpyval as sp, warnings
warnings.simplefilter("ignore")
seen={}
mods=[sp]+[importlib.import_module("surpyval."+m.name) for m in pkgutil.iter_modules(sp.__path__) if m.name not in("tests","pymc","torch")]
for M in mods:
    for k in dir(M):
        if k.startswith("_"): continue
        o=getattr(M,k)
        for nm in([k] if callable(o) else [])+[k+"."+q for q in dir(o) if not q.startswith("_") and (q.startswith("fit") or q in("log_likelihood_fn","log_likelihood","neg_ll","score","from_data","test"))]:
            t=o if nm==k else getattr(o,nm.split(".")[1],None)
            try: p=set(inspect.signature(t).parameters)
            except Exception: continue
            if ("c" in p or "censored" in p) and p&{"tl","tr","t"}: seen[nm]=sorted(p&{"tl","tr","t"})
allsrc=open("all_names.txt").read()
import re
print(len(seen)); print([ (k,v) for k,v in seen.items() if not re.search(r"\b"+k.split(".")[0]+r"\b",allsrc)])

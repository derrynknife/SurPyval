# the printed line at "no finite maximum", over the registry: raises? how long? and the same read back
import warnings; warnings.simplefilter("ignore")
import copy,time,json,collections,surpyval as sp; from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted
C=collections.Counter(); slow=[]; bad=[]
def line(m): return [l[22:35] if "not known" not in l else "not known" for l in repr(m).splitlines() if l.startswith("Maximum  ")]
for nm in CASE_BY_NAME:
    try: m=copy.deepcopy(fitted(nm))
    except Exception:
        try: m=copy.deepcopy(fitted(CASE_BY_NAME[nm]))
        except Exception: continue
    try: m.maximum="no finite maximum"
    except Exception: continue
    t=time.time()
    try: a=line(m); C[type(m).__name__,str(getattr(m,"maximum_exists","-")),tuple(a)]+=1
    except Exception as e: bad.append((nm,repr(e)[:80])); continue
    if time.time()-t>1: slow.append((nm,round(time.time()-t,1)))
    try: b=line(sp.from_dict(json.loads(json.dumps(m.to_dict()))))
    except Exception as e: C["read back",type(e).__name__]+=1; continue
    if a!=b: C["read back differs",type(m).__name__,tuple(a),tuple(b)]+=1
for k,v in sorted(C.items(),key=str):
    if "()" not in str(k): print(v,k)
print("raised",bad,"slow",slow)

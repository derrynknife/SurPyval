# lines about the maximum at each label over the conformance registry
import warnings; warnings.simplefilter("ignore")
import copy,collections; from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted
R=collections.defaultdict(set); two=set(); n=0
for nm in CASE_BY_NAME:
    try: m=copy.copy(fitted(nm))
    except Exception:
        try: m=copy.copy(fitted(CASE_BY_NAME[nm]))
        except Exception: continue
    if not hasattr(m,"maximum"): continue
    n+=1; k=[]
    for v in("verified","proven","not proven","local maximum","unverified","no finite maximum"):
        try: m.maximum=v; c=sum(l.startswith("Maximum") for l in repr(m).splitlines())
        except Exception as e: c=repr(e)[:40]
        k.append(c)
        if c not in(0,1): two.add((nm if isinstance(nm,str) else str(nm),v,c))
    R[tuple(k)].add(type(m).__name__)
print(n,"two:",two)
for k,v in R.items(): print(k,len(v),sorted(v)[:18])

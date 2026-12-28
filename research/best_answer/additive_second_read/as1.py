# every model kind of the conformance registry: does its printout change at "local maximum", and at "unverified"?
import warnings; warnings.simplefilter("ignore")
import copy,collections; from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted
R=collections.defaultdict(set); n=0
for nm in CASE_BY_NAME:
    try: m=copy.copy(fitted(nm) if isinstance(nm,str) else fitted(nm))
    except Exception as e:
        try: m=copy.copy(fitted(CASE_BY_NAME[nm]))
        except Exception as e2: R["nofit",repr(e2)[:60]].add(nm); continue
    if not hasattr(m,"maximum"): R["no maximum attribute"].add(type(m).__name__); continue
    out={}
    for v in("not proven","local maximum","unverified","no finite maximum"):
        try: m.maximum=v; out[v]=repr(m)
        except Exception as e: out[v]=repr(e)[:50]
    a=out["not proven"]; R["local line" if out["local maximum"]!=a else "no local line","unverified line" if out["unverified"]!=a else "NO unverified line","runoff line" if out["no finite maximum"]!=a else "no runoff line"].add(type(m).__name__); n+=1
print(n)
for k,v in R.items(): print(k,len(v),sorted(v)[:45])

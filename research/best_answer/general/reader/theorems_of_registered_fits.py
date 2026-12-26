# every registered conformance fit: which theorem is it given, under which options
import warnings,collections
warnings.simplefilter("ignore")
from surpyval.tests.conformance.registry import CASES,fitted
from surpyval.utils.maximum_check import options_of,measure_of,maximum_check
n=0
for c in CASES:
    try: m=fitted(c) if not hasattr(c,"values") else fitted(c.values[0])
    except Exception as e: continue
    n+=1
    if measure_of(m) is None: continue
    try: r=maximum_check(m); o=options_of(m)
    except Exception as e: print("ERR",getattr(c,"name",c),type(e).__name__,str(e)[:90]); continue
    if r.theorem or r.exists_theorem or o: print(getattr(c,"name",c),"|",type(m).__name__,type(getattr(m,"dist",None)).__name__,"| off",getattr(m,"offset",None),"lfp",getattr(m,"lfp",None),"zi",getattr(m,"zi",None),"| opts",o,"|",r.status,"|",r.theorem,"|",r.exists_theorem)
print(n)

"""measure_of() of every conformance model, as it is and as it was before `how`
was read of a model with a verdict."""
import sys,signal,warnings,collections; warnings.simplefilter("ignore")
from surpyval.tests.conformance.registry import CASES
from surpyval.utils import maximum_check as mc
k=int(sys.argv[1]); n=collections.Counter()
class Late(Exception): pass
def ring(*a): raise Late()
signal.signal(signal.SIGALRM,ring)
def before(m):
    if getattr(m,"maximum","not applicable") in (None,"not applicable"): return mc.measure_of(m)
    how=getattr(m,"method",None); return how if isinstance(how,str) and how in mc.MEASURES else getattr(m,"_optimises",None) or "likelihood"
for case in CASES[k::4]:
    try: signal.alarm(40); m=case.fit(case.data() if callable(case.data) else case.data)
    except Exception: n["no fit"]+=1; continue
    finally: signal.alarm(0)
    a,b=mc.measure_of(m),before(m); n[str(a)]+=1
    if a!=b: print("CHANGED",case.name,b,"->",a,getattr(m,"how",None))
print(dict(n))

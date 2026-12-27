"""model.solution of every model of the conformance suite: that it can be
read, and does not contradict the model."""
import sys,time,signal,warnings,collections; warnings.simplefilter("ignore")
from surpyval.tests.conformance.registry import CASES
from surpyval.utils.maximum_check import measure_of
k=int(sys.argv[1]); n=collections.Counter()
class Late(Exception): pass
def ring(*a): raise Late()
signal.signal(signal.SIGALRM,ring)
for case in CASES[k::4]:
    try:
        signal.alarm(40)
        m=case.fit(case.data() if callable(case.data) else case.data)
    except Late: n["fit too slow"]+=1; continue
    except Exception as e: n["fit: "+type(e).__name__]+=1; continue
    finally: signal.alarm(0)
    try:
        signal.alarm(60); t=time.time(); s=m.solution; p=str(s); quick=time.time()-t; q=s.count_optima(); o=s.optima; ex=s.exists; n["read"]+=1; n[q.how]+=1
        if quick>1: print("slow print",case.name,round(quick,1))
        if s.measure!=measure_of(m): print("measure",case.name)
        if s.status!=getattr(m,"maximum","not applicable"): print("status",case.name,s.status,getattr(m,"maximum",None))
        if q.how in("exactly","at most") and s.measure!="likelihood": print("THEOREM",case.name,s.measure,q)
        if q.how=="exactly" and ex is not True: print("exactly, but best answer",ex,case.name,q)
        if o is not None and q.number is not None and len(o)!=q.number: print("list",case.name,len(o),q)
        try: s.compare(); n["table"]+=1
        except Exception as e:
            n["table: "+type(e).__name__]+=1
            if type(e).__name__!="NotAvailable": print("compare",case.name,type(e).__name__,str(e)[:120])
    except Late: print("SLOW",case.name)
    except Exception as e: print("RAISES",case.name,type(e).__name__,str(e)[:160])
    finally: signal.alarm(0)
print(dict(n))

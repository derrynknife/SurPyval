"""The offered likelihood-ratio bounds by (class, method) that nothing works out, each once. PART of 3"""
import sys,time,signal,json,warnings,numpy as np,collections; import surpyval.tests.conformance.test_options as o; from surpyval.tests.conformance.shared import fresh_fit
warnings.simplefilter("ignore"); part=int(sys.argv[1]); kind=sys.argv[2]
swept={(c.model_class,s.method,s.kwargs.get("method")) for c in o.CASES for s in c.bounds}; done={(p.values[0].model_class,p.values[1],p.values[2]) for p in o._never_swept_params()}; ch={}
def rows(d):
    if isinstance(d,(dict,tuple)): return max(map(rows,d.values() if isinstance(d,dict) else d),default=0)
    return len(d) if hasattr(d,"__len__") else 0
for q in o._method_probe_params():
    c,n=q.values
    if c.name!="IndependenceCopula" and kind in o.also_offered(c,n) and (c.model_class,n,kind) not in swept|done: ch.setdefault((c.model_class,n),[]).append(c)
def stop(*a): raise TimeoutError
signal.signal(signal.SIGALRM,stop)
for i,((cl,n),cs) in enumerate(sorted(ch.items())):
    if i%3!=part%3: continue
    c=min(cs,key=lambda z:rows(z.data())); s=time.time(); signal.alarm(40)
    try: o.test_cb_method_a_kind_never_swept_is_worked_out.__wrapped__(c,n,kind) if hasattr(o.test_cb_method_a_kind_never_swept_is_worked_out,"__wrapped__") else o.test_cb_method_a_kind_never_swept_is_worked_out(c,n,kind); r="ok"
    except TimeoutError: r="over 150 s"
    except BaseException as e: r=type(e).__name__+" "+str(e)[:200]
    signal.alarm(0); print(c.name,n,kind,round(time.time()-s,1),r,flush=True)

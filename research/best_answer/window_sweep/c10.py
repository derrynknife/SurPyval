import sys; sys.path.insert(0,".")
from sweep import *
import surpyval as sp
for nm in("Beta4","GeneralizedF"):
    for kind in("L","R"):
        A,B,Z=rows(kind)
        for t,q in(("coded",A),("interval",B)):
            try:
                m=getattr(sp,nm).fit(**q); print(nm,kind,t,m.neg_ll(),m.params,getattr(getattr(m,"maximum_check",lambda:None)(),"status",None),flush=True)
            except Exception as e: print(nm,kind,t,repr(e)[:200],flush=True)

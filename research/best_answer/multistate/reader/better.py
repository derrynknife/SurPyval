"""How often a panel fit that ends at a peak is below a better answer that maximum_check() finds."""
import sys,time,warnings,signal
import numpy as np, surpyval as sp
from bat import visits,T,al,Slow
warnings.simplefilter("ignore"); np.seterr(all="ignore"); n=[0,0]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    for nm in ("two way","illness","chain","recovery"):
        K,tr=T[nm]; k,r,x,st,i=visits(s,K,tr); signal.alarm(100)
        try:
            m=sp.ParametricPanelMultiState.fit(x,st,i=i,transitions=tr,dist=sp.Weibull)
            if m.maximum not in("not proven","verified"): continue
            q=m.maximum_check(); n[0]+=1; print(s,nm,m.maximum,round(m.neg_ll(),6),"|",q.status,"|",str(getattr(q,"why",""))[:150],flush=True)
        except (Slow,Exception) as e: print(s,nm,type(e).__name__,flush=True)
        finally: signal.alarm(0)

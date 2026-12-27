"""Laws whose fit begins at another's: NormalPO, LogNormalPO, and the rest that are not in the frame.  FIRST LAST"""
import sys,json,warnings,time,signal,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from back import data
L=[("NPO",sp.PO(sp.Normal)),("LNPO",sp.PO(sp.LogNormal)),("GamPH",sp.PH(sp.Gamma)),("ExpWAFT",sp.AFT(sp.ExpoWeibull)),("WPO",sp.PO(sp.Weibull)),("LLPH",sp.PH(sp.LogLogistic))]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    k,_=data(s)
    for name,F in (L[:2] if s%2 else [L[2+s//2%4]]):
        t=time.time(); signal.alarm(120)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=F.fit(**k); o=[m.maximum,-float(m.neg_ll()),[float(v) for v in m.params],m.maximum_gap]
            except Exception as e: o=[type(e).__name__+": "+str(e)[:160]]
        signal.alarm(0); print(json.dumps([s,name]+o+[[str(q.message) for q in w],round(time.time()-t,2)]),flush=True)

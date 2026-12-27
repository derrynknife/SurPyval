import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from collections import Counter
inf=np.inf; C=Counter(); worst=Counter()
for s in range(250):
    g=np.random.default_rng(s); n=int(g.integers(4,16)); x=g.integers(1,9,n).astype(float); c=g.choice([0,0,1,1,-1],n); tr=np.where(g.random(n)<.6,x+g.integers(1,5,n),inf); tl=np.where(g.random(n)<.4,np.maximum(0,x-g.integers(1,4,n)),-inf); w=g.integers(1,4,n)
    m=((c==1)&np.isfinite(tr))|((c==-1)&np.isfinite(tl))
    lo=np.where((c==-1)&np.isfinite(tl),tl,x); hi=np.where((c==1)&np.isfinite(tr),tr,x)
    A=dict(x=x,c=c,n=w,tl=tl,tr=tr); B=dict(x=np.column_stack([lo,hi]),c=np.where(m,2,c),n=w,tl=tl,tr=tr)
    for e in("Nelson-Aalen","Kaplan-Meier","Fleming-Harrington"):
        r=[]
        for d in(A,B):
            try: k=sp.Turnbull.fit(**d,turnbull_estimator=e); r.append((k.sf([1.5,3.5,5.5,8.]),k.cb([1.5,3.5,5.5,8.]),float(np.ravel(k.rmst(tau=6.)["rmst"] if isinstance(k.rmst(tau=6.),dict) else 0)[0])))
            except Exception as q: r.append(repr(q)[:90])
        if isinstance(r[0],str) or isinstance(r[1],str): C["refused same" if r[0]==r[1] else "refused DIFFERENT"]+=1; 
        else:
            d=[np.nanmax(np.abs(np.asarray(p)-q)) if not np.isnan(np.asarray(p)).all() else 0 for p,q in zip(*r)]; ok=max(d)<1e-6 and all((np.isnan(np.asarray(p))==np.isnan(np.asarray(q))).all() for p,q in zip(*r)); C["same" if ok else "DIFFERS"]+=1
            if not ok and C["DIFFERS"]<4: print(s,e,d,A)
        if (isinstance(r[0],str) or isinstance(r[1],str)) and r[0]!=r[1] and C["refused DIFFERENT"]<4: print(s,r[0] if isinstance(r[0],str) else "FITS",r[1] if isinstance(r[1],str) else "FITS",A)
print(C)

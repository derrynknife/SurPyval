import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from collections import Counter
inf=np.inf; C=Counter()
for s in range(60):
    g=np.random.default_rng(s); n=14; life=g.weibull(1.6,n)*8+3; c=np.where(g.random(n)<.35,1,0); x=np.round(np.where(c==1,life*g.uniform(.3,.95,n),life),1); tr=np.where((c==1)&(g.random(n)<.8),np.round(life+g.uniform(0.2,3,n),1),inf); tr=np.where(tr<=x,x+1,tr)
    m=(c==1)&np.isfinite(tr); A=dict(x=x,c=c,tr=tr); B=dict(x=np.column_stack([x,np.where(m,tr,x)]),c=np.where(m,2,c),tr=tr)
    for nm,k in(("Weibull",dict(offset=True)),("LogNormal",dict(offset=True)),("Exponential",dict(offset=True)),("Weibull",dict(offset=True,lfp=True)),("Weibull",dict(lfp=True)),("Gamma",dict(offset=True)),("Weibull",dict(offset=True,how="MPP",heuristic="Turnbull"))):
        r=[]
        for d in(A,B):
            try:
                q=getattr(sp,nm).fit(**d,**k); r.append((q.neg_ll(),q.aic_c(),q.bic(),str(q.maximum),q.rmst()["tau"]))
            except Exception as e: r.append(type(e).__name__+str(e)[:60])
        t=nm+str(k)
        if isinstance(r[0],str) or isinstance(r[1],str): C[(t,"refused same" if r[0]==r[1] else "refused DIFFERENT")]+=1
        else:
            ok=np.allclose(r[0][:3]+r[0][4:],r[1][:3]+r[1][4:],atol=1e-4,rtol=1e-6) and r[0][3]==r[1][3]; C[(t,"same" if ok else "DIFFERS")]+=1
            if not ok: print(s,t,r)
for k,v in sorted(C.items()): print(k,v)

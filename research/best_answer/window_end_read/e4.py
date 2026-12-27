import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, time, pickle, sys
# Ordinary fits with windows: nothing may move. Seeds fixed: 0..59
out=[]
t0=time.time()
for s in range(60):
    g=np.random.default_rng(s); n=30; nm=("Weibull","Normal","GumbelLEV","LogNormal","Logistic","Gamma")[s%6]
    x=np.round(10+3*g.normal(size=n),2); tr=np.where(g.random(n)<.5,np.maximum(x,x+np.round(g.exponential(3,n),1)*(g.random(n)<.7)),np.inf); tl=np.where(g.random(n)<.3,x-np.round(g.exponential(3,n)+.1,1),-np.inf)
    if nm in("Weibull","LogNormal","Gamma"): tl=np.where(tl<=0,-np.inf,tl)
    c=np.where((g.random(n)<.2)&(tr==np.inf),1,0); Z=g.normal(size=(n,1))
    for w in("plain","PH","AFT","PO"):
        try:
            m=getattr(sp,nm).fit(x,c=c,tl=tl,tr=tr) if w=="plain" else getattr(sp,w)(getattr(sp,nm)).fit(x,Z=Z,c=c,tl=tl,tr=tr)
            out.append((s,nm,w,m.neg_ll(),np.asarray(m.params),str(m.maximum)[:20]))
        except Exception as e: out.append((s,nm,w,None,repr(e)[:80],""))
    if time.time()-t0>95: break
pickle.dump(out,open(sys.argv[1],"wb")); print(len(out),sum(o[3] is not None for o in out),time.time()-t0)

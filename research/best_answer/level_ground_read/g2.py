# The author's seven samples (and centred, in other units, with something held or bounded), on this checkout
import warnings,sys; import numpy as np, surpyval as sp
from surpyval.tests.univariate.regression.test_truncation import _PAST_LEVEL_GROUND as L
sys.path.insert(0,"."); src=open("g1.py").read(); exec(src[src.index("def sf("):src.index("R=[];t0")])
for i,(f,x,tr,Z,n,best) in enumerate(L):
    Z=np.asarray(Z,float); Z=Z.reshape(len(x),-1); x=np.array(x,float); tr=np.array(tr,float); n=np.array(n)
    kind=next(v for q,v in (("Hazards","PH"),("Accelerated","AFT"),("Odds","PO")) if q in type(f).__name__); d=f.dist.name; N=n.sum(); fails=n.sum()
    def go(t,shift=0.,**k):
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                m=f.fit(k.pop("x",x),Z=k.pop("Z",Z),tr=k.pop("tr",tr),n=n,**k); print("  ",t,"off the best by",f"{-m.neg_ll()+shift-best:.2e}",m.maximum,np.round(m.params,3),[str(w.message)[:60] for w in W]); return m
            except Exception as e: print("  ",t,type(e).__name__,str(e)[:160])
    print(i+1,kind,d,flush=True)
    m=go("as is")
    if m is not None: print("     by hand",byhand(kind,d,np.asarray(m.params),(x,np.zeros(len(x),int),n,np.zeros(len(x)),tr,Z))-best)
    go("center",center=True); 
    u=24.; go("ages x24",shift=N*np.log(u),x=x*u,tr=tr*u); go("ages /1000",shift=-N*np.log(1000),x=x/1000,tr=tr/1000); go("Z x100+5",Z=Z*100+5); go("Z/1000",Z=Z/1000)
    if m is not None:
        b=float(m.params[-1]); nm=m.parameter_names[-1]; go("last coefficient held at its best",fixed={nm:b}); go("held at 0",fixed={nm:0.})

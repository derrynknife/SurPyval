# shapes: every way to ask a Wald bound of additive models, with points named already among good ones
import warnings,itertools,numpy as np,surpyval as sp,collections
r=np.random.default_rng(109);Z=r.integers(0,2,(40,2)).astype(float);x=np.abs(5+3*r.gumbel(size=40))+.1
C=collections.Counter(); E={}
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); M=[getattr(sp,n).fit(x,Z=Z) for n in("WeibullAH","ExponentialAH","GumbelAH","NormalAH")]
def go(tag,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: o=np.asarray(f()); C["ok"]+=1
        except Exception as e: C["error"]+=1; E.setdefault(tag+(repr(e)[:110],),0); return
    said=[str(i.message) for i in w]; k=any("bound is nan at" in s for s in said); nan=np.isnan(o).any()
    C["nan" if nan else "fine","said nan" if k else "", "said none" if not said else "said"]+=1
Z1,Z3=[0.,1.],np.array([[0.,1.],[1.,1.],[0.,0.]])
for m in M:
    nm=type(m).__name__+m.distribution.name if hasattr(m.distribution,"name") else str(m.distribution)
    for b in("two-sided","lower","upper"):
        for on in("sf","ff","Hf","hf","df"):
            for t,z in((5.,Z1),([5.],Z1),(.01,Z1),([.01,5.,np.nan],Z1),([.01,5.,np.nan],Z3),(5.,Z3),([.01],Z3),([np.inf,.01,5.],Z3),([.01,.02],Z1)): go(("cb",nm,on,b,str(t),np.shape(z)),lambda:m.cb(t,z,on=on,bound=b))
        for p,z in((.5,Z1),([.5],Z1),([.1,.5],Z1),([.1,.5,1.],Z3),(.5,Z3),([.001],Z1)): go(("q",nm,b,str(p),np.shape(z)),lambda:m.quantile_cb(p,z,bound=b))
        for on in("sf","ff","Hf"):
            if hasattr(m,"cb_tvc"): go(("tvc",nm,on,b),lambda:m.cb_tvc([.01,3.,8.,np.nan],[0.,4.],[[0.,1.],[1.,0.]],on=on,bound=b)); 
print(C); [print(k) for k in list(E)[:12]]

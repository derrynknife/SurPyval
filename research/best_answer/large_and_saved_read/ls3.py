import warnings, numpy as np, surpyval as sp
from surpyval.utils import linalg
r=np.random.default_rng(109); n=40; Z=r.integers(0,2,(n,2)).astype(float); x=5+3*r.gumbel(size=n); 
def q(f,*a,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); 
        try: o=np.asarray(f(*a,**k)).round(3).tolist()
        except Exception as e: o=repr(e)[:120]
    return o,[str(i.message)[:230] for i in w]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ms={"Weibull":sp.AH(sp.Weibull).fit(np.abs(x)+.1,Z=Z),"Gumbel":sp.AH(sp.Gumbel).fit(x,Z=Z),"Exponential":sp.ExponentialAH.fit(np.abs(x)+.1,Z=Z)}
for nm,m in ms.items():
    print("==",nm,m.params.round(4))
    for on in("sf","hf"):
        for t in ([np.nan],[-1.],[0.],[2.,np.nan],[2.,-1.],[np.inf]):
            o=q(m.cb,t,[0.,1.],on=on); print(on,t,o[0],*["\n      ! "+s for s in o[1]])
    for p in ([0.],[1.],[.5,1.],[np.nan],[.01,.5]):
        o=q(m.quantile_cb,p,[0.,1.]); print("q",p,o[0],*["\n      ! "+s for s in o[1]])

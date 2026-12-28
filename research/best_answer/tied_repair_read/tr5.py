import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp; from surpyval.recurrent import GeneralizedRenewal as GR; from surpyval.recurrent.renewal.fit_mixin import RenewalFitMixin as F
src=open("tr1.py").read(); body=src[src.index("    r=np.random"):src.index("    for nm in(")]
g={"np":np,"s":41}; exec("if 1:\n"+body,g)
o=F._multistart
def ms(fit_once,inits,user,neg_ll=None,polish=None):
    for x0 in inits: 
        ok=F._finite_at(neg_ll,x0); print("  start",x0,float(neg_ll(np.array(x0,float))),ok, end=" ")
        if ok:
            r=fit_once(x0); print("->",r.fun,r.x,str(r.get("message"))[:50])
        else: print()
    return o(fit_once,inits,user,neg_ll,polish)
F._multistart=staticmethod(ms)
for x in(g["x"],g["x"]/g["u"]):
    try: GR.fit(x,i=g["i"],c=g["c"],kijima="i")
    except Exception as e: print(repr(e)[:80])
    print("gaps",np.diff(x)[:3])

"""Every law of the package, plain, copied, pickled and as an empty subclass: still ours?"""
import copy,pickle,surpyval as sp,surpyval.recurrent as rec,warnings; warnings.simplefilter("ignore")
from surpyval.utils.aliases import is_own
from surpyval.utils.own_law import is_a_law
n=0
for mod in (sp,rec):
    for k in dir(mod):
        o=getattr(mod,k,None)
        if isinstance(o,type) or not is_a_law(o): continue
        n+=1; r=[is_own(o)]
        for f in (copy.copy,copy.deepcopy,lambda q:pickle.loads(pickle.dumps(q))):
            try: r.append(is_own(f(o)))
            except Exception as e: r.append(type(e).__name__)
        if not all(q is True for q in r): print(k,r)
print(n,"laws looked at")
import numpy as np
for t,f in (("Hypoexponential",lambda:sp.Hypoexponential(3)),("Discretize",lambda:sp.Discretize(sp.Weibull)),("Spline",lambda:rec.SplineNHPP([1.,2.,3.])),("ChangePoint",lambda:rec.ChangePoint(rec.CrowAMSAA))):
    try: o=f(); print(t,is_own(o),is_own(copy.copy(o)))
    except Exception as e: print(t,type(e).__name__,str(e)[:90])

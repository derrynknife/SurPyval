import warnings, numpy as np, surpyval as sp
from surpyval.tests.univariate.parametric.test_every_peak import THREE
from surpyval.univariate.parametric.fitters import _one_curve as oc, _curve_ceiling as cc
real=oc.every_peak
def only2(c): return [real(c)[1]]
oc.every_peak=only2                       # the search finds only the second peak
import surpyval.univariate.parametric.fitters.mle as mle
keep=[(m,n,getattr(m,n)) for m in (mle,cc) for n in dir(m) if n in("prove","proof_of","ceiling_above","prove_curve","_proven_by_ceiling")]
print([(m.__name__,n) for m,n,_ in keep])
P=cc.Proof
for m,n,_ in keep: setattr(m,n,lambda *a,**k:P(None,"off",0))
with warnings.catch_warnings():
    warnings.simplefilter("ignore"); m=sp.Weibull.fit(**THREE,init=[679.47,.12885])
oc.every_peak=real
for a,n,f in keep: setattr(a,n,f)
print(m.maximum,m.params)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); print(m.solution.count_optima())
print([str(x.message) for x in w]); print(m.solution); 
try: print(m.solution.compare())
except Exception as e: print(e)

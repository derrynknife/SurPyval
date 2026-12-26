import copy,pickle,surpyval as sp,functools
from surpyval.univariate.regression.frailty._variance_proof import proven_name as p
for d in (sp.Weibull,sp.Exponential): print(p(d),p(copy.copy(d)),p(copy.deepcopy(d)),p(pickle.loads(pickle.dumps(d))),[k for k,v in vars(d).items() if callable(v)])
class F:
    def __call__(s,*a): return 1
for f in (lambda *a:1,functools.partial(max,1),F()): w=copy.copy(sp.Weibull); w.log_hf=f; print(repr(p(w)))

import warnings,surpyval as surv,re
t=open("surpyval/tests/univariate/regression/test_truncation.py").read(); i=t.index("those at 2 keep a rate"); print(t[i-60:i+420])
from surpyval.tests.univariate.regression.test_truncation import _AT_SOME
F,d,l=_AT_SOME[4]
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); m=F.fit(**d); print(m.maximum,-m.neg_ll(),"limit",l,[str(q.message)[:200] for q in w])

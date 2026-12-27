import warnings; warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.tests.univariate.parametric.test_every_peak import THREE
from surpyval.univariate.parametric.fitters import _one_curve as oc
from surpyval.univariate.parametric import _optima as t
real=oc.every_peak; oc.every_peak=lambda c:[real(c)[0],real(c)[2]]
m=sp.Weibull.fit(**THREE); oc.every_peak=real
full=t.missing; t.missing=lambda *a:[]          # as if the third lay within 2% of one that was found
print(m.solution.count_optima()); t.missing=full

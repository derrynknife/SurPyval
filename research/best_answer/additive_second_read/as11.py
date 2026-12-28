import warnings; warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.tests.univariate.regression.test_truncation import _RARE
x,tr,Z,n=_RARE[0]; m=sp.WeibullAH.fit(x,Z=Z,tr=tr,n=n); print(m.maximum,m.maximum_exists)

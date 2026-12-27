import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.tests.univariate.parametric.test_curve_ceiling import _sample,_curve
from surpyval.univariate.parametric.fitters import _one_curve as oc,_truncated_maximum as tm
d=_sample("Weibull",112); print({k:np.asarray(v).tolist() for k,v in d.items()}); c=_curve("Weibull",d); D=sp.SurpyvalData(**d); print(tm.best_limit(sp.Weibull,D))
b=np.geomspace(1e-6,60,45); v=oc.follow(c,b).value; print([(float("%.2g"%x),round(float(y),7)) for x,y in zip(b,v)][::3]); m=sp.Weibull.fit(**d); print(m.maximum,-m.neg_ll(),m.params); print(m.maximum_check())

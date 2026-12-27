import warnings,numpy as np,surpyval as sp
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
with warnings.catch_warnings(): warnings.simplefilter("ignore"); m=sp.ParametricCompetingRisks.fit([[0,1],[0,1],[2,2],[2,2]],["a","b",None,None],c=[2,2,1,1],dist=sp.Weibull)
with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); m.cif(np.array([1.,2.]),"a"); print([(v.category.__name__,str(v.message)[:300]) for v in w])
for s in (2e4,1e5,3e5,5e5):
    d=J.prepare(["a","b"],[sp.LogNormal]*2,np.array([[0.,1.]]*2),np.array([2,2]),np.ones(2),np.array(["a","b"],dtype=object),np.array([[-np.inf,np.inf]]*2)); th=np.array([.5*s,s,1.2,1.8]); d.adapt(th); print("sigma",s,"chance",J.window_probability(0,d.rows[0],d,J.split(th,d.sizes)),"F",sp.LogNormal.ff(np.array([1.]),.5*s,s),"age",d.rows[0].early.size, "weights",d.rows[0].W.sum())

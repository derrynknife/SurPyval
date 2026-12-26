import pickle,sys,warnings,numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters import mse as M
def go(d,x,c=None,n=None,how="MSE",**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=d.fit(x,c=c,n=n,how=how,**k)
    q=m.maximum_check() if hasattr(m,'maximum_check') else None; f=q and (q.status,q.maximum_exists,q.gap)
    return m,f,[str(i.message)[:110] for i in w]
m,f,w=go(sp.LogNormal,[1.21e7,3.46e7],None,[3,1]); print("A",m.params,"F",m.ff(np.array([1.21e7,3.46e7])),f,w)
for d in (sp.GumbelLEV,sp.Gumbel,sp.Normal):
    m,f,w=go(d,[[1,1],[5,5],[2,5]],[1,0,2]); print("B",d.name,m.params,m.ff(np.array([1.,2,5])),f,w)

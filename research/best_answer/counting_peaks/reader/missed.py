# seed 90401: the peaks a search missed, listed by a count
import warnings, numpy as np, collections
import surpyval as sp
from surpyval.tests.univariate.parametric.test_every_peak import THREE
from surpyval.univariate.parametric.fitters import _one_curve as oc, mle
C=collections.Counter()
def view(tag,m):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); q=m.solution.count_optima()
    s=m.solution; print(tag,"|",m.maximum,q.number,q.how,"n_optima",s.n_optima,[ (np.round(o.params,4).tolist(),round(o.below_best,4)) for o in s.optima]); print("    ",[str(x.message)[:230] for x in w]); return s
real=oc.every_peak
def drop(which):
    def f(curve):
        t=real(curve); return [p for i,p in enumerate(t) if i not in which]
    return f
for which in ((1,),(2,),(1,2),(0,)):
    for kw in ({}, {"w":np.full(8,2.0)}):
        oc.every_peak=drop(which)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); 
            d=dict(THREE); 
            try: m=sp.Weibull.fit(**d,**kw)
            except Exception as e: print(which,kw.keys(),type(e).__name__,str(e)[:200]); continue
        oc.every_peak=real
        s=view((which,list(kw)),m)
        nl=m.neg_ll()
        for o in s.optima[1:]:
            v=sp.Weibull.fit(**d,**kw,fixed=dict(zip(("alpha","beta"),o.params))) if False else None
        if len(s.optima)>1: print("    ",s.compare().loc[["below_best","relative_likelihood"]].astype(float).round(3).to_string().replace("\n","\n     "))
        print("    ",str(s).replace("\n","\n     "))
# random three-peak-like data: is n_optima ever above the count
rng=np.random.default_rng(90401)
for k in range(150):
    n=np.maximum(np.round(np.array(THREE["n"])*np.exp(.8*rng.normal(size=8))),1).astype(int)
    x=np.array(THREE["x"],float)*np.exp(.1*rng.normal(size=(8,1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: m=sp.Weibull.fit(**{**THREE,"n":n,"x":x})
        except Exception as e: C[type(e).__name__]+=1; continue
        a=m.solution.n_optima; q=m.solution.count_optima(); b=m.solution.n_optima
    C[(m.maximum,a,q.how,q.number,b)]+=1
    if q.how=="exactly" and b!=q.number: print("!!",k,a,q,b)
    if any(o.below_best<-1e-9 for o in m.solution.optima or []): print("neg",k,m.solution.optima)
print(C)

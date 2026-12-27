import warnings,numpy as np,surpyval as sp
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); m=sp.ParametricCompetingRisks.fit([[0,1],[0,1],[2,2],[2,2]],["a","b",None,None],c=[2,2,1,1],dist=sp.Weibull); print(m.maximum,float(m.neg_ll()),m.models["a"].params); [print("  warns:",str(v.message)[:160]) for v in w]
    k=len(w); t=np.array([1.,2.]); print("cif",m.cif(t,"a"),"right",-np.expm1(-2*sp.Weibull.Hf(t,*m.models["a"].params))/2,"warnings from cif",len(w)-k)

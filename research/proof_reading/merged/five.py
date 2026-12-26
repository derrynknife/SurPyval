import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from scipy import stats,optimize
import surpyval.tests.univariate.parametric.test_ceilings_ask_for_their_likelihood as t, surpyval.tests.univariate.parametric.test_shape_proof_hypotheses as h, surpyval.tests.univariate.parametric.test_spacings_proof as s
x=np.asarray(t.ages("Beta"),float); c=np.asarray(t.C); L=.05*x.min(); m=t.quiet_fit("Beta",sp.SurpyvalData(x,t.C,tl=L)); print("x",x,"c",c,"tl",L,m.params)
def f(q):
    a,b=np.exp(q); return -(np.sum(np.where(c==0,stats.beta.logpdf(x,a,b),np.where(c==1,stats.beta.logsf(x,a,b),np.log(np.maximum(stats.beta.cdf(x,a,b)-stats.beta.cdf(L,a,b),1e-300)))))-len(x)*stats.beta.logsf(L,a,b))
o=min((optimize.minimize(f,[a,b],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=3000)) for a in(-3,-1,0,1,3) for b in(-3,-1,0,1,3)),key=lambda o:o.fun)
print("mine at the fit",f(np.log(m.params)),"fit says",float(m.neg_ll()),"| my best",np.exp(o.x),o.fun,"package there",float(sp.Beta._neg_ll_func(m.surv_data,*np.exp(o.x),0,0,1)),"| stored",m.surv_data.x,m.surv_data.c,m.surv_data.n,m.surv_data.tl)
for n in ("GeneralizedGamma","ExpoWeibull"):
    m=h.fitted(n,how="MPS"); print(n,m.data["x"],m.params, s.best_exists(getattr(sp,n),s.spacings_of(np.asarray(m.data["x"],float),np.asarray(m.data["c"]),np.asarray(m.data["n"]))))

import warnings,numpy as np,surpyval as sp,inspect; warnings.simplefilter("ignore")
import surpyval.tests.univariate.parametric.test_spacings_proof as s, surpyval.tests.univariate.parametric.test_shape_proof_hypotheses as h, surpyval.tests.univariate.parametric.test_ceilings_ask_for_their_likelihood as t
rows=s.spacings_of([5.],[0],[1]); print("spacings",rows)
for n in ("ExpoWeibull","GeneralizedGamma","Gamma","Weibull","LogNormal"):
    try: print(n,s.best_exists(getattr(sp,n),rows))
    except Exception as e: print(n,type(e).__name__,e)
for n in ("ExpoWeibull","Weibull"):
    try: m=getattr(sp,n).fit([5.],how="MPS"); print("fit",n,m.params,m.maximum_exists,m.maximum_check())
    except Exception as e: print("fit",n,type(e).__name__,str(e)[:300])
print("F at 5 for an ExpoWeibull with median 5:",sp.ExpoWeibull.ff(np.array([5.]),5/np.log(2)**.5,2.,1.))
for n in ("GeneralizedGamma","ExpoWeibull"):
    m=h.fitted(n,how="MPS"); q=m.maximum_check(); print(n,"MPS",m.maximum,m.maximum_exists,q.status,q.exists_theorem,q.why[:200])
x=t.ages("Beta"); d=sp.SurpyvalData(x,t.C,tl=.05*x.min()); m=t.quiet_fit("Beta",d); q=m.maximum_check(); print("Beta tl",m.maximum,m.params,q)
from scipy import stats,optimize
c=np.asarray(t.C); f=lambda q:-(np.sum(np.where(c==0,stats.beta.logpdf(x,*np.exp(q)),stats.beta.logsf(x,*np.exp(q))))-len(x)*stats.beta.logsf(.05*x.min(),*np.exp(q)))
print("mine",min(optimize.minimize(f,[a,b],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=3000)).fun for a in(-1,0,1,3) for b in(-1,0,1,3)),"fit",m.neg_ll())
xg=np.array([6.4,8.3,4.4,4.4,7.1,1.1,4.9,1.9]); cg=np.array([1,-1,-1,1,-1,1,1,1]); e=np.array([4.4,-np.inf,-np.inf,.3,-np.inf,.8,.6,.7]); m=sp.Gompertz.fit(xg,cg,tl=e); q=m.maximum_check(); print("Gompertz",m.maximum,m.maximum_exists,m.params,-m.neg_ll(),q)

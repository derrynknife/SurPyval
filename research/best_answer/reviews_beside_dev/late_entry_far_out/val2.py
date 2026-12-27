"""Likelihood and slope of regressions on rows in windows at random parameters: to be written by two trees and compared."""
import sys,numpy as np,surpyval as sp,warnings,json,time; from autograd import grad; warnings.simplefilter("ignore")
from surpyval.univariate.regression._likelihood import regression_neg_ll
r=np.random.default_rng([271226,44]); out=[]; t0=time.time(); n=16
for q in range(int(sys.argv[2])):
    nm=str(r.choice(["LogNormal","Weibull","LogLogistic","Gamma","Gompertz","InverseGaussian"])); kind=str(r.choice(["AFT","PH","PO"])); x=np.round(10*r.weibull(1.8,n)+.6,3); Z=r.normal(size=(n,1)); c=r.choice([0,1,-1,2],n); X=np.where((c==2)[:,None],np.c_[x,x*1.3],np.c_[x,x]); tl=x*r.choice([.02,.5,.999]); tr=np.where(c==1,np.inf,x*r.choice([1.31,3,1e6]))
    try:
        F=getattr(sp,kind)(getattr(sp,nm)); 
        import surpyval.univariate.regression._likelihood as LK
        from surpyval.utils.surpyval_data import SurpyvalData
        m=F.fit(X,Z=Z,c=c,tl=tl if q%2 else None,init=None) if False else None
        d=SurpyvalData(X if (c==2).any() else x,c,None,np.c_[tl,tr]); d.add_covariates(Z)
        u=r.uniform; sg=10**u(0,5); far=q%3; p=np.array(dict(LogNormal=lambda:[-u(.01,3)*sg**2,sg] if far else [u(5,60),10**u(-2,0)],Weibull=lambda:[10**u(-9,-1),10**u(-1.5,1.2)] if far else [10**u(1.5,6),10**u(0,1.5)],LogLogistic=lambda:[10**-u(1,40),u(.5,12)] if far else [10**u(2,20),u(1,15)],Gamma=lambda:[10**u(-1,1.5),10**u(.5,4)] if far else [10**u(1,2.5),10**u(-3,-1)],Gompertz=lambda:[u(-.3,1),10**u(0,4)],InverseGaussian=lambda:[10**u(-2,1),10**u(-3,4)])[nm]()+[r.normal()*(sg**2*.05 if nm=="LogNormal" and far and kind=="AFT" else 1)]); v=float(regression_neg_ll(F,d,*p)); g=grad(lambda p:regression_neg_ll(F,d,*p))(p); out.append([q,nm,kind,p.tolist(),v,np.asarray(g).tolist()])
    except Exception as e: out.append([q,nm,kind,type(e).__name__,str(e)[:90]])
json.dump(out,open(sys.argv[1],"w")); print(len(out),round(time.time()-t0,1),[o for o in out if len(o)==5][:3])

"""ph_best_iff_only_censored, its conditions worked out from the Lean text (linear
programmes and the best flat law), beside WeibullPH's answer."""
import warnings,numpy as np,surpyval as sp
from scipy.optimize import linprog,minimize
warnings.simplefilter("ignore"); np.seterr(all="ignore"); agree=0;bad=[];cnt={}
for seed in range(260):
    r=np.random.default_rng([seed,101]); N=int(r.integers(4,14)); p=int(r.integers(1,3)); Z=np.round(r.normal(size=(N,p)),1) if r.random()<.5 else r.integers(0,2,(N,p))*1.
    X=np.c_[np.ones(N),Z]
    if np.linalg.matrix_rank(X)<=p: continue
    x=np.round(np.exp(r.normal(0,.6,N)),2)+.01; F=x*np.exp(.5*Z[:,0])>np.exp(r.normal(.1,r.choice([.2,.8]),N)); n=r.integers(1,4,N); y=np.log(x)
    # rule: c+kappa z >= y where running, <= y where failed
    s=np.where(F,1,-1); rule=linprog(np.zeros(p+1),A_ub=s[:,None]*X,b_ub=s*y,bounds=[(None,None)]*(p+1)).status==0
    # separated: d'x>=0 where failed, <=0 where running, not all 0
    G=s[:,None]*X; sep=linprog(-G.sum(0),A_ub=-G,b_ub=np.zeros(N),bounds=[(-1,1)]*(p+1)).fun<-1e-7
    lean=False
    if not rule and not sep:
        f=lambda k:-np.sum(n*np.where(F,np.log(-np.expm1(-np.exp(X@k))),-np.exp(X@k))); g=lambda k:-X.T@(n*np.where(F,np.exp(X@k)/np.expm1(np.exp(X@k)),-np.exp(X@k)))
        k=minimize(f,np.zeros(p+1),jac=g,method="BFGS",options=dict(gtol=1e-9)).x; e=np.exp(X@k); S=np.sum(n*np.where(F,e/np.expm1(e),-e)*y); lean=S>0
        if abs(S)<1e-6: continue
    try: m=sp.WeibullPH.fit(x=x,c=np.where(F,-1,1),n=n,Z=Z); pk=m.maximum
    except Exception as ex: pk=type(ex).__name__
    fit=pk in("verified","not proven"); cnt[(rule,sep,lean,pk)]=cnt.get((rule,sep,lean,pk),0)+1
    if fit!=lean: bad.append((seed,rule,sep,lean,pk))
print(cnt); print("differ",bad)

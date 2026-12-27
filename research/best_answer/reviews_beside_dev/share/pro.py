"""How a fit of share.py changes as one parameter is moved far off and the rest fitted anew: whether it is a peak."""
from one import *
from scipy.optimize import minimize
D,X,kw,st,ww=GOT; warnings.simplefilter("ignore"); np.seterr(all="ignore")
m=D.fit(X,**kw); d=m.surv_data; p=np.array(m.params); q=m.lfp_p; W=ww
def ll(a,b,l): 
    v=D._neg_ll_func(d,a,b,0.,0.,1/(1+np.exp(-l))); return float(v) if np.isfinite(v) else 1e9
j=int(sys.argv[2]); l0=np.log(q/(1-q)) if q<1 else 34.
print(D.name,sys.argv[1],m.maximum,p,q,-m._neg_ll,"own",-ll(*p,l0))
pos=[b[0]==0 for b in D.bounds]
for k in (.1,.3,1,3,10,100):
    a=p.copy(); a[j]*=k; o=1-j
    best=1e9
    for l in (l0,l0-2,l0+3,2.):
        for s in (1.,k,1/k):
            f=lambda v:(ll(a[0],p[1]*s*np.exp(v[0]) if pos[1] else p[1]*s+v[0],v[1]) if j==0 else ll(p[0]*s*np.exp(v[0]) if pos[0] else p[0]*s+v[0]*max(1,abs(p[0])),a[1],v[1]))
            r=minimize(f,[0.,l],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=2000)); 
            if r.fun<best: best=r.fun; at=r.x
    print("  %s x %g: %.9f"%("ab"[j],k,-best),at)

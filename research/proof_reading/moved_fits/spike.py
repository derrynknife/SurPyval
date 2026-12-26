"""Where the moved fits end: exact slope and curvature (Newton's gain), the spread at each unit, what is said."""
import sys, warnings, numpy as np, mpmath as mp, surpyval as sp
from autograd import grad, hessian
warnings.simplefilter("ignore"); np.set_printoptions(precision=4,suppress=False,linewidth=170)
Fs={"Gumbel":sp.GumbelDistributional,"Weibull":sp.WeibullDistributional,"LogNormal":sp.LogNormalDistributional,"Normal":sp.NormalDistributional,"Logistic":sp.LogisticDistributional}
def data(part,s):
    r=np.random.default_rng([77,part,s]); n=int(r.integers(6,14)); x=np.round(5*r.weibull(1.2,n)+.05,2); Z=r.normal(size=(n,1)).round(1); c=(r.random(n)<.25).astype(int); c[0]=0
    if s%4==0: c=np.where(r.random(n)<.2,-1,c); c[0]=0
    if s%5==0: Z=np.round(Z)
    return x,Z,c
for a,q,s in (("Weibull",1,68),("Weibull",1,77),("LogNormal",2,71),("LogNormal",2,7),("Weibull",2,27),("Normal",2,27),("Gumbel",2,86),("Normal",2,77),("Logistic",2,77),("Gumbel",2,79)):
    x,Z,c=data(q,s); 
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=Fs[a].fit(x,Z,c=c)
    p=np.ravel(m.params).astype(float); sc=np.maximum(np.abs(p),1e-3)
    f=lambda u: m.model.neg_ll(m.data,*(p+u*sc)); g=grad(f)(np.zeros(4)); H=hessian(f)(np.zeros(4)); ev=np.linalg.eigvalsh(H)
    gain=float(g@np.linalg.pinv(H)@g/2) if np.all(np.isfinite(H)) else None
    try: se=np.sqrt(np.diag(np.asarray(m.covariance())))
    except Exception as e: se=type(e).__name__
    ex=getattr(m,"maximum_exists","-")
    D=np.array([[float(v) for v in m.model._dist_params_at(Z[i:i+1],p)] if False else 0 for i in range(1)])
    par2=p[1]*np.exp(p[3]*Z[:,0]); print(f"{a} {q}/{s} n={len(x)} failed={int((c==0).sum())}",m.maximum,"nll %.4f"%m.neg_ll(),"exists",ex,"warnings",len(w),"\n   p",p,"se",se,"\n   newton gain",gain,"curvature",ev,"\n   second parameter over the failures",np.sort(par2[c==0]).round(8))

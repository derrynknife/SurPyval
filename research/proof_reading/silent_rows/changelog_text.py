"""Each sentence of the changelog text: with and without rows running at 0, labels, warnings, log-likelihood, counts."""
import warnings, numpy as np, surpyval as sp, json, sys
out=[]
def go(t,f,*a,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f(*a,**k); out.append((t,getattr(m,"maximum",None),round(float(m.neg_ll()),5),len(w)))
        except Exception as e: out.append((t,type(e).__name__,str(e)[:60],0))
for s in range(6):
    r=np.random.default_rng([77,s]); n=40; x=np.r_[3*r.weibull(.8,n//2),12*r.weibull(4,n//2)]+.01; c=(r.random(n)<.15).astype(int); Z=r.normal(size=(n,1))
    x0,c0,Z0=np.r_[x,0.,0.],np.r_[c,1,1],np.r_[Z,r.normal(size=(2,1))]
    go(f"{s} Weibull",sp.Weibull.fit,x0,c=c0); go(f"{s} Weibull lfp",sp.Weibull.fit,x0,c=c0,lfp=True)
    go(f"{s} mixture",sp.MixtureModel.fit,x0,c=c0,dist=sp.Weibull,m=2)
    for k in ("WeibullAFT","WeibullPH","WeibullAH","LogNormalAFT","GammaPO"): go(f"{s} {k}",getattr(sp,k).fit,x0,Z0,c=c0)
json.dump(out,open(sys.argv[1],"w"))

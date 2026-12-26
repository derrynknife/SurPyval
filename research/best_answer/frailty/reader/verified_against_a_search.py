# verified fits against a search over theta and all else with the 30-digit integral's formula in doubles; moved fits must not be proven
import sys,time,warnings,numpy as np,surpyval as sp
from collections import Counter
from scipy.optimize import minimize
from surpyval.univariate.regression.frailty import _variance_proof as V,_other_variance_proof as O
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng(int(sys.argv[1])); C=Counter(); bad=[]; t0=time.time()
F={"gamma":"gamma","lognormal":"lognormal","inverse_gaussian":"inverse_gaussian"}
while time.time()-t0<50:
    N=int(rng.integers(6,24)); G=int(rng.integers(2,8)); g=rng.integers(0,G,N); u=rng.gamma(1/.7,.7,G)[g]; x=np.round((rng.exponential(size=N)/u)**(1/1.5)*5+.1,1); c=(rng.random(N)<.25).astype(int); Z=np.round(rng.normal(size=(N,1)),1); n=np.where(rng.random(N)<.2,3,1); fam=list(F)[rng.integers(3)]; base=["Weibull","Exponential"][rng.integers(2)]
    try: m=(sp.WeibullFrailty if base=="Weibull" else sp.ExponentialFrailty).fit(x,Z,c=c,n=n,groups=g,family=fam) if False else sp.regression.frailty.FrailtyFitter.create(getattr(sp,base),fam).fit(x,Z,c=c,n=n,groups=g)
    except AttributeError as e:
        from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
        try: m=FrailtyFitter.create(getattr(sp,base),fam).fit(x,Z,c=c,n=n,groups=g)
        except ValueError as e2: C["refused"]+=1; continue
    except ValueError: C["refused"]+=1; continue
    q=m.maximum_check(); C[fam,q.status]+=1
    if q.status=="beaten": C["beaten by over 1e-4"]+=q.by>1e-4; print("  beaten",fam,base,q.by,float(m.theta),q.params[-1],m.maximum)
    if q.status!="proven": continue
    inv=np.unique(g,return_inverse=True)[1]; L=V.Layout(x,np.where(c==0,0,-1),n.astype(float),Z,inv,[V.Cause(base,m.dist_params,m.beta,np.array([0]))]); A=L.atoms; ph=L.to_phi()
    def f(p):
        th=np.exp(p[-1]); h=p[:-1].copy()
        if fam=="gamma":
            if h[A.shape_at].size and np.any(h[A.shape_at]<=0): return 1e10
            H=np.add.reduceat(np.exp(A.Y@h+A.offset),A.starts); v=h@A.linear+np.log(h[A.shape_at])@A.shape_n+sum(np.log1p(th*np.arange(int(d))).sum()-(d*np.log1p(th*q)+(np.log1p(th*q)/th if th*q>1e-12 else q)) for d,q in zip(A.D,H))
        else: h[A.levels]+=-np.log(th)*(fam!="lognormal"); v=O._Profile(A,fam,h).terms(h,1/th)[0]
        return -v if np.isfinite(v) else 1e10
    top=max(-minimize(f,np.r_[ph+rng.normal(size=ph.size)*.1,s],method="Nelder-Mead",options=dict(xatol=1e-8,fatol=1e-11,maxiter=700)).fun for s in(-6.,-1.,1.5,4.))+L.constant
    if top>m.log_likelihood()+q.gap+1e-8 if callable(getattr(m,"log_likelihood",None)) else top>-m._neg_ll+q.gap+1e-8: bad.append((fam,base,top,q.gap,x.tolist(),c.tolist(),n.tolist(),g.tolist(),Z.ravel().tolist()))
print(sys.argv[1],{str(k):v for k,v in C.items()},"beaten",len(bad)); [print(b) for b in bad[:2]]

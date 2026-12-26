"""No maximum "proven" where two covariate values are next to equal?"""
import sys, numpy as np
from scipy.optimize import minimize
from surpyval.utils.covering_laws import LAWS
from surpyval.utils.covering_proof import cover
np.seterr(all="ignore"); law=sys.argv[1]; first,last=map(int,sys.argv[2:4])
def data(rng,m,mu,b,lo,hi):
    # ages in windows from a logistic shape, by its quantiles
    l=rng.uniform(0,.4,m); r=rng.uniform(.6,1,m); u=rng.random(m)
    z=lambda v:mu+b*v; F={"logit":lambda z:1/(1+np.exp(-z)),"cloglog":lambda z:-np.expm1(-np.exp(z))}[law]
    Q={"logit":lambda p:np.log(p/(1-p)),"cloglog":lambda p:np.log(-np.log1p(-p))}[law]
    p=F(z(l))+u*(F(z(r))-F(z(l))); return l,(Q(p)-mu)/b,r
got=0
for seed in range(first,last):
    rng=np.random.default_rng([seed,41]); b=8.
    # group 0 early or late so that it runs off; g and h around different middles
    A=data(rng,8,-4-0*b,b,0,1); g=data(rng,12,-5.5,b,0,1); h=data(rng,12,-2.5,b,0,1)
    z0=3; la,ra=A[0][:z0],A[2][:z0]; ya=la+(ra-la)*rng.uniform(.7,.97,z0) if law=="cloglog" and 0 else la+(ra-la)*rng.uniform(.02,.06,z0)
    l=np.r_[la,g[0],h[0]]; y=np.r_[ya,g[1],h[1]]; r=np.r_[ra,g[2],h[2]]
    def run(d):
        x=np.r_[np.zeros(z0),np.ones(12),np.full(12,1+d)]
        L=LAWS[law](np.c_[np.ones(x.size),x],l,y,y,r,np.ones(x.size))
        return L,cover(L,[-4.,0.,6.],most=60000)
    L0,c0=run(0.)
    if not c0.none: print(seed,"base:",c0.proven,c0.none,c0.at,c0.gap); continue
    got+=1
    for d in (2.**-40,2.**-46,-2.**-40):
        L,c=run(d)
        # the best of three separate predictors, at one b, that some (k, b) has
        def val(q):
            mg,mh,lb=q; k1=(mh-mg)/d; k0=mg-k1; return -L.value(np.array([k0,k1,np.exp(lb)]))[0]
        best=min((minimize(val,s,method="Nelder-Mead",options=dict(maxiter=4000,xatol=1e-9,fatol=1e-11)) for s in ([-5.5,-2.5,2.],[-2.5,-5.5,2.])),key=lambda m:m.fun)
        mg,mh,lb=best.x; m0=mg-(mh-mg)/d
        print(seed,"d=%.1e"%d,"none" if c.none else "proven" if c.proven else "not known","value %.6f"%c.value,"| a member: %.6f"%-best.fun,"mu0 %.2g"%m0,"FALSE" if c.none and -best.fun>c.value+1e-6 else "")
print("bases without a maximum",got)

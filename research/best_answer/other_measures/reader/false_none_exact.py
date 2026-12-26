# the false "none", in 40 digits: best Normal, and one LogNormal member with an offset
import mpmath as mp, numpy as np, warnings, surpyval as sp
from scipy.optimize import minimize
from surpyval.univariate.parametric.fitters import offset_spacings as o, spacings_proof as spp
mp.mp.dps=40
for d,lim,x,n in ((sp.LogNormal,"N",[16.0,16.68,23.95,36.631],[1,8,58,1]),(sp.Weibull,"G",[13.77,15.13,19.28,21.143],[1,1,54,1])):
    X=[mp.mpf(str(v)) for v in x]
    def meas(F,f):
        P=[F(v) for v in X]; s=mp.log(P[0])+mp.log(1-P[-1])+sum(mp.log(b-a) for a,b in zip(P,P[1:]))
        return s+sum((k-1)*mp.log(f(v)) for k,v in zip(n,X) if k>1)
    if lim=="N":
        L=lambda m,s: meas(lambda v:mp.ncdf(v,m,s),lambda v:mp.npdf(v,m,s))
        M=lambda g,m,s: meas(lambda v:mp.ncdf(mp.log(v-g),m,s),lambda v:mp.npdf(mp.log(v-g),m,s)/(v-g))
        start=[23.,4.]
    else:
        L=lambda m,s: meas(lambda v:1-mp.exp(-mp.exp((v-m)/s)),lambda v:mp.exp((v-m)/s-mp.exp((v-m)/s))/s)
        M=lambda g,a,b: meas(lambda v:1-mp.exp(-((v-g)/a)**b),lambda v:b/a*((v-g)/a)**(b-1)*mp.exp(-((v-g)/a)**b))
        start=[19.,2.]
    r=minimize(lambda p:-float(L(*p)) if p[1]>0 else 1e9,start,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-13,maxiter=2000))
    grad=mp.mpf(0)+max(abs(mp.diff(lambda t:L(t,r.x[1]),r.x[0])),abs(mp.diff(lambda t:L(r.x[0],t),r.x[1])))
    rows=spp.spacings_of(x,np.zeros(4),np.array(n,float)); ov=o._Offsets(d,rows); l0=ov.best_at(1.,ov.start(1.))
    b=max((ov.best_at(1-t,l0[2])+(1-t,) for t in np.linspace(.002,.1,50)),key=lambda q:q[0]); p=ov.params(b[3],b[2])
    print(d.name,"limit law",mp.nstr(-r.fun,14),"slope there",mp.nstr(grad,3),"| member",p.tolist(),mp.nstr(M(*map(mp.mpf,p)),14),"|",o.best_offset(d,rows).exists)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=d.fit(x,n=n,how="MPS",offset=True)
    print("  fit",m.gamma,m.params,m.maximum_check().status,m.maximum_exists,[str(i.message)[:90] for i in w])

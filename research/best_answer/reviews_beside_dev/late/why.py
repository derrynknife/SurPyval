import numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.regression.frailty import frailty_fitter as ff,_entry_interval as ei
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
from scipy.optimize import minimize; from autograd import grad
src=open("off.py").read(); exec(src[src.index("T0="):src.index("for si,")]); S={a[0]:a[1:] for a in sets}
orig=ei.ran_off
def spy(nl,u,b,A,n):
    r=orig(nl,u,b,A,n); print("  asked: result",r,"u",np.round(u,4),"min mean H %.3g"%(np.min(A/np.maximum(n,1))),"at the fit %.7f"%nl(np.array(u,float)))
    k,way=ei._TO_THE_END[b[0][0].name]; far=np.array(u,float)
    if b[0][0].name=="Weibull": way/=min(np.exp(far[1]),1)
    far[k]+=way*ei._FAR; free=[i for i in (far.size-1,*range(far.size-1)) if i!=k]
    f=lambda v:(lambda w:nl(w))(np.array([dict(zip(free,v)).get(i,far[i]) for i in range(far.size)]))
    import autograd.numpy as anp
    def low(v):
        at=[far[i] for i in range(far.size)]
        for i,q in zip(free,v): at[i]=q
        return nl(anp.array(at))
    for t in (u[-1],u[-1]+ei._FAR,0.):
        s=np.r_[t,far[free[1:]]]; m=minimize(low,s,jac=grad(low),method="BFGS"); n=minimize(lambda v:(lambda y:y if np.isfinite(y) else 1e10)(float(low(v))),s,method="Nelder-Mead",options=dict(maxiter=4000,xatol=1e-9,fatol=1e-11)); print("   start",np.round(s,2),"value %.7f"%low(s),"BFGS %.7f"%m.fun,m.message[:40],m.nit,"at",np.round(m.x,3),"| Nelder-Mead %.7f"%n.fun,np.round(n.x,3))
    return r
ff.ran_off=spy
for nm,d,l in (("sim4","Weibull","lognormal"),("sim4","Weibull","positive_stable"),("sim4","Exponential","positive_stable")):
    x,g,tl=S[nm]; print(nm,d,l); FrailtyFitter.create(getattr(sp,d),l).fit(x,groups=g,tl=tl)

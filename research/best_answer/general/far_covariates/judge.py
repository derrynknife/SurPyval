import sys; sys.path.insert(0,"/tmp/claude-0/s/744131240918/scratchpad/w/sw")
import sweep as S, numpy as np, surpyval as sp, warnings
from scipy.optimize import minimize
from scipy.special import expit
v=sp.__file__.split("/")[-3]; print("=====",v)
def show(name,seed,q=None):
    x,Z,c,kw,wide=S.data(name,seed); s=[30.,300.,-300.][seed%3]; M=S.MODELS[name]
    for sh in (s,0.):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); m=M.fit(x,Z=Z+sh,c=c,**kw); n=len(w)
            r=m.param_cb("coef_0",method="lr") if q is None else m.cb([float(np.median(x))],Z=np.full(Z.shape[1],sh),on="sf",method="lr")
            print(name,seed,"shift",sh,"nll",round(float(m.neg_ll()),8),"lr",np.ravel(r).tolist(),[str(z.message)[:130] for z in w[n:]],flush=True)
    return x,Z,c
for seed in (1,19):
    x,Z,c=show("LogisticPO",seed)
    if v!="b2": continue
    y=(x-x.mean())/x.std(); X=Z; sp_=lambda z:np.logaddexp(0,z)
    for sign in(1.,-1.):
        def nll(p,co):
            b=np.exp(p[0]); z=b*y+p[1]+X@np.r_[co,p[2:]]; 
            return np.sum(np.where(c==0,-p[0]-z+2*sp_(z),np.where(c==1,sp_(z),sp_(z)-z)))+0*sign
        def prof(co): return min(minimize(nll,np.r_[k,np.zeros(X.shape[1])+0],args=(co,),method="BFGS").fun for k in(0,1,2,3))
        def prof2(co):
            best=9e9
            for k in (0,1,2,3):
                for a in (-20,-5,0,5,20): 
                    r=minimize(nll,np.r_[k,a,np.zeros(X.shape[1]-1)],args=(co,),method="Nelder-Mead",options=dict(maxiter=4000,maxfev=4000,xatol=1e-9,fatol=1e-11)); best=min(best,r.fun)
            return best
        if sign<0: break
        top=min(prof2(u) for u in np.linspace(-6,12,37)); print("   by hand: x",x.round(3).tolist(),"c",c.tolist(),"wide",Z[:,0].std())
        for co in (-0.5337911,-1,-2,-2.6857981,-3.2871774,-5,-20,-100,-500): print("    coef",co,"deviance",round(2*(prof2(co)-top),4))
show("LogNormalPH",11); show("WeibullPO",6,"sf")

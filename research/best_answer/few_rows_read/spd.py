import numpy as np, time, warnings; warnings.simplefilter("ignore"); np.seterr(all="ignore")
from surpyval.utils import autograd_gamma_compat as ag, saddle_point as sp
from surpyval.univariate.parametric.distributions import _temme as T
import surpyval as s
def t(f,n=7):
    f(); k=max(1,int(.02/max(1e-7,_o(f)))); return min(_o(lambda:[f() for _ in range(k)])/k for _ in range(n))*1e6
def _o(f): a=time.perf_counter(); f(); return time.perf_counter()-a
r=np.random.default_rng(0); R={}
for n in (1,4,16,17,32,64,65,1000,100000):
    x=r.uniform(.01,.3,n)
    if n<=1000 or 1:
        for nm,(a,b) in dict(easy=(3.,5.),mid=(500.,900.),big=(1e8,2e8)).items():
            X=np.minimum((a+1)/(a+b+2)*(r.uniform(.3,1,n) if nm=="easy" else 1-r.uniform(.2,8,n)/np.sqrt(a)),1); R["cf",nm,n]=t(lambda:ag.beta_cf(a,b,X),3)
    if n<=100: 
        X=np.full(n,.2); X[-1]=np.nan if n>1 else .2; R["cf nan",n]=t(lambda:ag.beta_cf(3.,5.,X),3)
        a=np.full(n,3.);a[-1]=1e10; X=np.full(n,.2); X[-1]=.4999; R["cf onehard",n]=t(lambda:ag.beta_cf(a,np.where(a>5,1e10,5.),X),2)
        R["cf allhard",n]=t(lambda:ag.beta_cf(1e10,1e10,np.full(n,.49999)),2)
    y=r.normal(size=n)*.05
    R["sum",n]=t(lambda:T._sum(y,.05)); R["h",n]=t(lambda:T.h(y)); R["bd0",n]=t(lambda:sp.bd0(5+y,5.)); R["bd0far",n]=t(lambda:sp.bd0(5+20*y,5.3)); R["st",n]=t(lambda:T.small_tail(y,.05))
    z=np.exp(y*20); G=s.GeneralizedF
    for nm in("log_sf","log_df"): R["GF",nm,n]=t(lambda:getattr(G,nm)(z,0.,1.,1.,.5)); 
    R["GFbig",n]=t(lambda:G.log_sf(z,0.,1.,.01,1e-5)); R["Gam",n]=t(lambda:s.Gamma.log_sf(100+10*y,100.,1.))
import pickle,sys; pickle.dump(R,open(sys.argv[1],"wb"))

import warnings,sys; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, autograd.numpy as anp
from laws import mine,my_process
np.seterr(all="ignore")
r=np.random.default_rng(2026); n=40
x=np.round(r.weibull(1.8,n)*10+1,2); c=(np.arange(n)%4==0).astype(int); Z=np.where((np.arange(n)//4)%2,1.,-1.)[:,None]
which=sys.argv[1]
if which=="dist":
  for q in ("Weibull","LogNormal","Normal"):
    D=mine(q); m=sp.Distributional(D).fit(x,Z=Z,c=c); k=m.maximum_check()
    base=np.asarray(m.params[:2],float)
    # one failure takes the whole of the named half: a law closing on it, no effect of Z
    at=x[c==0][5]; best=[]
    for s in (1e-1,1e-3,1e-6,1e-9):
        p={"Weibull":(at,1/s),"LogNormal":(np.log(at),s),"Normal":(at,s)}[q]
        with np.errstate(all="ignore"): v=np.where(c==0,np.log(.5*(np.nan_to_num(getattr(sp,q).df(x,*p))+ (np.exp(-x/9)/9 if q!="Normal" else (lambda z: 1/(1+np.exp(z))*(1-1/(1+np.exp(z)))/3)((x-9)/3)))),np.log(D.sf(x,*p))).sum()
        best.append(round(float(v),2))
    print(q,m.maximum,m.maximum_exists,k.status,k.why[:160],"|",k.theorem,"| ll at fit",round(-m.neg_ll(),3) if callable(m.neg_ll) else m.neg_ll,"spike",best)
if which=="cop":
  import surpyval.multivariate as mv
  y=np.round(x*.5+5*r.random(n),2)
  for q in ("Weibull","LogNormal"):
    m=mv.Clayton.fit(np.c_[x,y],margins=[mine(q)]*2); k=m.maximum_check(); print(q,m.maximum,m.maximum_exists,k,"|",[getattr(a,"maximum",None) for a in getattr(m,"margins",[])])
if which=="cp":
  base=type(sp.CrowAMSAA)
  class Mine(base):
    def cif(s,x,a,b): x=anp.array(x); return (x+b*(x-anp.log(1+x)))/a
    def iif(s,x,a,b): x=anp.array(x); return (1+b*x/(1+x))/a
    def log_iif(s,x,a,b): return anp.log(s.iif(x,a,b))
  Mine.__name__=base.__name__; Mine.__module__="users_law"; D=Mine()
  t=np.sort(np.round(r.random(24)*30,2)); m=sp.ChangePoint(D).fit(np.r_[t,31],c=[0]*24+[1]); k=m.maximum_check()
  print(m.maximum,m.maximum_exists,k.status,k.why,"|",m.params, type(m).__name__, getattr(m,"_no_highest_point",None))
if which=="mpp":
  W=type(sp.Weibull)
  class M(W):
    def mpp_y_transform(s,y,*p): return anp.log(y/(1-y))
    def mpp_inv_y_transform(s,y,*p): return 1/(1+anp.exp(-y))
    def sf(s,x,a,b): return 1/(1+(x/a)**b)
    def ff(s,x,a,b): return 1-s.sf(x,a,b)
  M.__name__="Weibull_"; M.__module__="users_law"
  m=M("Weibull").fit(x,how="MPP"); k=m.maximum_check(); print(m.maximum,m.params,k.status,k.gap,k.why[:150],k.theorem); print(sp.LogLogistic.fit(x,how="MPP").params, sp.Weibull.fit(x,how="MPP").params)
  for q in ("Weibull","Exponential","LogNormal"):
    D=mine(q); xs=np.array([2.,5.,5.5,14.]); m=D.fit(xs,how="MPS"); k=m.maximum_check()
    def mps(*p):
        F=np.r_[0,D.ff(xs,*p),1]; return np.log(np.diff(F)).sum()
    P=np.asarray(m.params,float); g=[mps(*( (u,s) if q!="LogNormal" else (np.log(u),1/s))) if q!="Exponential" else mps(1/u) for u in np.linspace(1,20,300) for s in (.5,1,2,5,20,100,1e4,1e6)]
    print(q,"MPS",m.maximum_exists,k.status,k.why[:120],k.theorem,"at fit",round(mps(*P),5),"grid best",round(np.nanmax(g),5),P)

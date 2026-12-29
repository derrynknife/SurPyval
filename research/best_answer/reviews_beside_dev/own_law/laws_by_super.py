"""Laws of a user's own written in unusual ways: each is a family with its cumulative hazard halved (twice: a quarter), so
that everything about it is known from the family."""
import warnings, copy, pickle, sys, traceback
import numpy as np, surpyval as sp
warnings.simplefilter("ignore"); sys.setrecursionlimit(600)
P = dict(Weibull=(10.,2.), Exponential=(.1,), Gamma=(2.,.2), LogNormal=(2.,.5), LogLogistic=(10.,3.), ExpoWeibull=(10.,2.,1.3),
 Normal=(10.,2.), Gumbel=(10.,2.), GumbelLEV=(10.,2.), Logistic=(10.,2.), Rayleigh=(8.,), Gompertz=(.1,.05), BirnbaumSaunders=(.6,10.),
 InverseGaussian=(10.,30.), GeneralizedGamma=(2.,.5,.7), GeneralizedF=(2.,.5,.4,.6), Beta=(2.,3.), Uniform=(2.,20.))
def two(f): return lambda self,x,*p: f(super(type(self),self),x,*p)
bad=[]; n=0
def look(tag, law, fam, p, k, names=("Hf","sf","ff","df","hf","log_sf","log_ff","log_df","qf","mean","moment")):
    global n
    x = fam.qf(np.array([.05,.3,.6,.9]), *p); S=np.exp(-k*fam.Hf(x,*p)); h=k*fam.hf(x,*p)
    u=np.array([.05,.3,.6,.9])
    want=dict(Hf=-np.log(S),sf=S,ff=1-S,hf=h,df=h*S,log_sf=np.log(S),log_ff=np.log(1-S),log_df=np.log(h*S),qf=fam.qf(1-(1-u)**(1/k),*p))
    for f in names:
        n+=1
        try:
            if f in ("mean","moment"):
                from scipy.integrate import quad
                e=fam.qf(np.array([1e-12,.5,1-1e-13]),*p); lo=fam.support[0]; lo=p[0] if np.isnan(lo) else lo
                sfk=lambda t: float(np.exp(-k*fam.Hf(np.array([t]),*p))[0]); hi=e[2] if name in ("Beta","Uniform") else fam.qf(np.array([1-1e-15]),*p)[0]
                far=60*hi if np.isfinite(hi) and name not in ("Beta","Uniform") else hi
                pts=[e[1],hi]
                if np.isfinite(lo): want[f]=max(lo,0)+sum(quad(sfk,u,v,limit=400)[0] for u,v in zip([max(lo,0),*pts],[*pts,far]) if v>u)
                else: want[f]=sum(quad(sfk,u,v,limit=400)[0] for u,v in zip([0,*pts],[*pts,far]) if v>u)-quad(lambda t:1-sfk(t),-200,0,limit=400)[0]
                got=law.mean(*p) if f=="mean" else law.moment(1,*p); tol=2e-3
            else: got=getattr(law,f)(u if f=="qf" else x,*p); tol=1e-6
            if not np.allclose(got,want[f],rtol=tol,atol=1e-9): bad.append((tag,f,np.ravel(got)[:2],np.ravel(want[f])[:2]))
        except RecursionError: bad.append((tag,f,"RECURSION",""))
        except Exception as e: bad.append((tag,f,type(e).__name__,str(e)[:150]))
for name,p in P.items():
    fam=getattr(sp,name); T=type(fam); k0=.5
    class Hf(T):
        def Hf(self,x,*p): return super().Hf(x,*p)/2
    class Sf(T):
        def sf(self,x,*p): return super().sf(x,*p)**.5
    class Ls(T):
        def log_sf(self,x,*p): return super().log_sf(x,*p)/2
    class HviaS(T):
        def Hf(self,x,*p): return -np.log(super().sf(x,*p))/2
    class All(T):
        def Hf(self,x,*p): return super().Hf(x,*p)/2
        def hf(self,x,*p): return super().hf(x,*p)/2
        def qf(self,u,*p): return super().qf(1-(1-np.asarray(u))**2,*p)
    class Mix:
        def Hf(self,x,*p): return super().Hf(x,*p)/2
    class Mixed(Mix,T): pass
    for C in (Hf,Sf,Ls,HviaS,All,Mixed): look(f"{name}.{C.__name__}",C(f"My{name}"),fam,p,.5)
    # a class on a class
    class HH(Hf):
        def Hf(self,x,*p): return super().Hf(x,*p)/2
    class HS(Hf):
        def sf(self,x,*p): return super().sf(x,*p)**.5
    class SH(Sf):
        def Hf(self,x,*p): return super().Hf(x,*p)/2
    class HL(Hf):
        def log_sf(self,x,*p): return super().log_sf(x,*p)/2
    class Hh(Hf):
        def hf(self,x,*p): return super().hf(x,*p)
    class Plain(Hf): pass
    for C,k in ((HH,.25),(HS,.25),(SH,.25),(HL,.25),(Hh,.5),(Plain,.5)): look(f"{name}.{C.__name__}",C(f"My{name}"),fam,p,k)
    # functions on an object, copied and pickled
    o=copy.copy(fam); o.Hf=lambda x,*q: fam.Hf(x,*q)/2; look(name+".object",o,fam,p,.5); look(name+".deepcopy",copy.deepcopy(o),fam,p,.5)
    c=copy.copy(o); c.Hf=fam.Hf; look(name+".back",c,fam,p,1.)
    s=copy.copy(fam); look(name+".copy",s,fam,p,1.)
print(n,"asked,",len(bad),"off")
from collections import Counter

for b in bad:
    if b[2] is not None and not (isinstance(b[2],str) and b[2]=="RECURSION"): print(str(b)[:330])

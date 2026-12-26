"""Laws, paths and processes of the user's own, made from the package's: what is said of each."""
import warnings, copy, pickle, numpy as np, surpyval as sp
from surpyval import degradation as dg
from surpyval.degradation._path_proof import path_answer
from surpyval.degradation import path_models as pm
warnings.simplefilter("ignore")
class P1(type(dg.LinearPath)): pass
class P2(type(dg.ExponentialPath)): pass
class P3(dg.SplinePath): pass
def show(tag,m):
    e=m.maximum_exists
    try: c=m.maximum_check()
    except Exception as er: c=type(er).__name__
    print(tag,"|",e,"|",getattr(m,"maximum",None),"|",getattr(c,"status",c),"|",getattr(c,"why",""))
r=np.random.default_rng(5); t=np.array([1.,2,3,4,5])
i=np.repeat(range(8),5); x=np.tile(t,8); b=np.repeat(r.normal(1,.2,8),5); y=b*x+r.normal(0,.1,40)
for name,p in (("pkg",dg.LinearPath),("own",P1())):
  for pop in ("moments","reml"):
    show(f"DA {name} {pop}",dg.DegradationAnalysis.fit(x,y,i,threshold=20.,path=p,population_method=pop))
show("DA own+link",dg.DegradationAnalysis.fit(x,y,i,threshold=20.,path=P1(),population_method="reml"))
Z=np.repeat([0.,0,0,0,1,1,1,1],5)
try: show("DA own Z",dg.DegradationAnalysis.fit(x,y,i,threshold=20.,path=P1(),population_method="reml",Z=Z))
except Exception as e: print(type(e).__name__,e)
ey=np.exp(.3*t)+r.normal(0,.05,5)
for p in (dg.ExponentialPath,P2()): print(type(p).__name__,path_answer(p,t,ey,p.fit(t,ey)))
sm=np.r_[0,np.cumsum(r.gamma(2,1,5))]; xs=np.tile(np.arange(6.),4); ys=np.concatenate([np.r_[0,np.cumsum(r.gamma(2,1,5))] for _ in range(4)]); ii=np.repeat(range(4),6); zz=np.repeat([0.,0,1,1],6)
for F in (dg.GammaProcess,dg.WienerProcess):
  M=type("Mine",(F,),{})
  for f in (F,M):
    for z in (None,zz):
      m=f.fit(xs,ys,ii,20,Z=z); show(f"{F.__name__} {f.__name__} Z={z is not None}",m)
      show("   copied",copy.deepcopy(m))
class Law(type(sp.Normal)): pass
law=Law.__new__(Law); law.__dict__.update(vars(sp.Normal))
dx=np.repeat([1.,2,3,4],3); dy=10-dx+r.normal(0,.3,12)
for d in (sp.Normal,law):
  try: show(f"destr {type(d).__name__}",dg.DestructiveDegradation.fit(dx,dy,threshold=3.,distribution=d))
  except Exception as e: print("destr",type(d).__name__,type(e).__name__,str(e)[:200])
# paths without noise and REML
for name,p in (("pkg",dg.LinearPath),("own",P1())):
  for pop in ("moments","reml"):
    try: show(f"R=0 {name} {pop}",dg.DegradationAnalysis.fit(x,np.repeat(np.arange(1,9.),5)*x,i,threshold=20.,path=p,population_method=pop))
    except Exception as e: print("R=0",name,pop,type(e).__name__,str(e)[:160])

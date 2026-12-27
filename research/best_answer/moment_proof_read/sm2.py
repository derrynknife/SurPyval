import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, copy, time, json
from surpyval.univariate.regression import _moment_proof as P
X=np.array([1.,3.,6.,10.,4.,7.]);Z=np.array([0.,0.,1.,1.,0.,2.])
F={"WA":sp.WeibullAFT,"WP":sp.WeibullPH,"LN":sp.LogNormalAFT,"LL":sp.AFT(sp.LogLogistic)}
m=sp.WeibullPH.fit(X,Z,how="MPS"); print(repr(m.maximum_check())); print(repr(sp.WeibullPH.fit(X,Z,how="MOM").maximum_check()))
print("-- repeated"); m=sp.WeibullAFT.fit(X,np.c_[Z,2*Z],how="MPS"); print(m.phi_params,m.maximum_exists,m.maximum_check().why)
class Own(type(sp.Weibull)): pass
m=sp.WeibullAFT.fit(X,Z,how="MOM"); m.dist=Own("Weibull")
for f in(lambda:m.maximum_exists,lambda:m.maximum_check().why,lambda:P.moment_fit_exists(m),lambda:P.check_moment_fit(m)):
    try: print(f())
    except Exception as e: print("RAISES",repr(e))
try: print(sp.AFT(Own("Weibull")).fit(X,Z,how="MPS").maximum_check())
except Exception as e: print(repr(e)[:200])
print("-- a Fitter of the user's own")
class MyAFT(type(sp.WeibullAFT)): pass
try: f=MyAFT(sp.Weibull); q=f.fit(X,Z,how="MPS"); print(q.maximum_check().status, q.maximum_exists)
except Exception as e: print(repr(e)[:200])
print("-- moved by eps: status, gap")
for nm,f in F.items():
  for how in("MOM","MPS"):
    m=f.fit(X,Z,how=how); o=[]
    for part in("phi_params","dist_params","params"):
      for e in(1e-10,1e-9,1e-8,1e-7,1e-6,1e-4):
        k=copy.deepcopy(m); setattr(k,part,np.asarray(getattr(m,part))*(1+e)); c=k.maximum_check(); o.append((part[:3],e,c.status[:3],c.gap and float("%.1e"%c.gap)))
    print(nm,how,o)
print("-- saved")
for how in("MOM","MPS"):
    m=sp.WeibullAFT.fit(X,Z,how=how); d=json.loads(json.dumps(m.to_dict())); b=sp.from_dict(d); print(b.maximum_exists,repr(b.maximum_check()),{k:v for k,v in d.items() if "max" in k})
    k=sp.from_dict(b.to_dict()); print(k.maximum_exists,k.maximum_check().status)
    json.dump(d,open(f"sm_{how}.json","w"))
print("-- explained / near"); 
for x,z in(([2.,4.,8.,16.],[1,2,3,4]),([2.,4.,8.,16*(1+1e-13)],[1,2,3,4]),([3.,3.,3.],[0,1,0]),([1e-300,1e300,1.],[0,1,0])):
  for how in("MOM","MPS"):
    try: c=sp.WeibullAFT.fit(x,z,how=how).maximum_check(); print(x,how,c.status,c.gap)
    except Exception as e: print(x,how,repr(e)[:150])
print("-- size")
r=np.random.default_rng(5)
for n in(1000,20000,200000):
    z=r.normal(size=(n,3)); x=np.exp(z@[.1,.2,.3])*r.weibull(2,n)
    for how in("MOM","MPS"):
        t=time.time(); m=sp.WeibullAFT.fit(x,z,how=how); t1=time.time(); c=m.maximum_check(); print(n,how,round(t1-t,2),round(time.time()-t1,2),c.status,c.gap)

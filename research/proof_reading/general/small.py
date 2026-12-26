import numpy as np, mpmath as mp, warnings; warnings.simplefilter("ignore")
from surpyval.utils.enclosures import *; from surpyval.utils.enclosures import Iv,Jet
from surpyval.utils.enclosures_special import *; from surpyval.utils.box_proof import *
from surpyval.utils.box_proof import evaluate
mp.mp.dps=700
def ref(a,x):   # log P and its derivatives in a, by the series
    a=mp.mpf(a);x=mp.mpf(x)
    f=lambda a: mp.log(sum(x**n/mp.rf(a+1,n) for n in range(60)))+a*mp.log(x)-x-mp.loggamma(a+1)
    h=a*mp.mpf(10)**-150
    return f(a),(f(a+h)-f(a-h))/(2*h),(f(a+h)-2*f(a)+f(a-h))/h**2
for a in (1e-100,1e-140,1e-150,1e-153,1e-154,1e-155,1e-160,1e-200,1e-300):
    o=evaluate(lambda p:log_gammainc(p[0],Iv(2.0)),np.array([[a]]),np.array([[a]]),2)
    v,d,h=ref(a,2.0)
    ok=[float(r.lo.ravel()[0])<=t<=float(r.hi.ravel()[0]) for r,t in((o.value,v),(o.slope,d),(o.bend,h))]
    print(a,ok,"slope",o.slope.lo[0,0],o.slope.hi[0,0],"exact",mp.nstr(d,6))
t=lambda p: log_gammainc(p[0],Iv(np.array([2.0])))
for b in (1e-155,1e-100,.1): 
    o=evaluate(t,np.array([[1e-160]]),np.array([[b]]),2); print("box to",b,"slope",o.slope.lo,o.slope.hi)
for b in (1e-155,):
  for name,f in (("upper",lambda p:log_gammaincc(p[0],Iv(2.0))),("beta a",lambda p:log_betainc(p[0],Iv(2.0),Iv(.3))),("beta b",lambda p:log_betainc(Iv(2.0),p[0],Iv(.3)))):
    for a in (1e-140,1e-160,1e-200):
        o=evaluate(f,np.array([[a]]),np.array([[a]]),2); print(name,a,o.value.lo,o.value.hi,"D",o.slope.lo[0,0],o.slope.hi[0,0],"H",o.bend.lo[0,0,0],o.bend.hi[0,0,0])

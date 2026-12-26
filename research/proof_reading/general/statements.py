import numpy as np
from surpyval.utils.box_proof import *
from surpyval.utils.box_proof import evaluate
from surpyval.utils.enclosures import *
from surpyval.utils.enclosures import Iv
import surpyval; print(surpyval.__file__, trusted())
# A: inf - inf inside a bounded function, x=p0, y=p1 : y/(x+y) - x/10
def A(p):
    P = log(p[1]) - log(p[0])
    return exp(-softplus(-P)) - 0.1*p[0]
o=evaluate(A,np.array([[0.,0.]]),np.array([[1.,1.]]),2)
print("A box U",o.value.hi,"Dx",o.slope.lo[0,0],o.slope.hi[0,0])
for x in (0.,1e-300,1e-6,.5):
    q=evaluate(A,np.array([[x,0.]]),np.array([[x,0.]]),0).value; print("  y=0 x=",x,q.lo,q.hi)
# B: likelihood -inf at the fit, a parameter with one value only
def B(p): return log(p[1]) - p[0].square()
for lo,hi in ((0.,0.),):
    print("B", local_maximum(B,[0.,0.],[-np.inf,0.],[np.inf,0.]))
    print("B prove", prove_maximum(B,[0.,0.],[-1,0.],[1,0.],-np.inf,[-np.inf,0.],[np.inf,0.])[:4])
# C: norm of a slope that underflows
def C(p): return p[0]*1e-170 - p[0].square()
m=local_maximum(C,[0.]); print("C within",m.within,"true",5e-171,"gap",m.gap)
# D: second derivatives bounded, slopes not, one function at a time over finite ranges
F={'log':log,'log1p':log1p,'log1mexp':log1mexp,'gammaln':gammaln,'log1p_ratio':log1p_ratio,'exp_ratio':exp_ratio,'log_ndtr':log_ndtr,'softplus':softplus,'exp':exp,'expm1':expm1,'inv':lambda t:1/t,'sq':lambda t:t.square(),
 **{f'pow{k}':(lambda t,k=k:power(t,k)) for k in (-1.,0.,.5,1.,1.5,2.,2.5)}, **{f'base{b}':(lambda t,b=b:power(constant(b),t)) for b in (0.,.5,2.)}}
bad=[]
g=[-1e308,-1e200,-1000.,-2.,-1.,-.5,-1e-300,0.,5e-324,1e-300,.5,1.,2.,40.,1e5,1e200,1e308]
for n,f in F.items():
    for i,a in enumerate(g):
        for b in g[i:]:
            o=evaluate(lambda p:f(p[0]),np.array([[a]]),np.array([[b]]),2)
            if np.isfinite(o.bend.size).all() and not np.isfinite(o.slope.size).all(): bad.append((n,a,b,o.slope.lo[0,0],o.slope.hi[0,0],o.value.hi[0]))
print("D",len(bad),bad[:12])

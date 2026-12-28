# (1) full rank old and new on random matrices; (2) delta_method_se at the edge of a domain; (4) a proof with no work left
import importlib.util,sys,warnings; warnings.simplefilter("ignore")
from fractions import Fraction
import numpy as np, surpyval as sp
from surpyval.univariate.regression import _covering as c
def old(Z):
    rows={tuple(z) for z in Z.tolist()}; left=[[Fraction(1),*map(Fraction,r)] for r in sorted(rows)]
    for j in range(Z.shape[1]+1):
        p=next((r for r in left if r[j]),None)
        if p is None: return False
        left.remove(p); left=[[a-r[j]/p[j]*q for a,q in zip(r,p)] for r in left]
    return True
r=np.random.default_rng(106); bad=0; full=0
for i in range(20000):
    n,q=int(r.integers(1,9)),int(r.integers(0,5)); Z=r.integers(-1,2,(n,q)).astype(float) if i%2 else r.integers(0,3,(n,q))*r.choice([.1,.3,1/3],q)
    if q>1 and i%3==0: Z[:,-1]=2*Z[:,0]+1
    if q>1 and i%7==0: Z[-1,-1]=np.nextafter(Z[-1,-1],9)
    a,b=old(Z),c._full_rank(Z); bad+=a!=b; full+=a
print("rank: differ",bad,"of 20000; full",full, "no rows",old(np.zeros((0,2))),c._full_rank(np.zeros((0,2))))
from surpyval.utils.linalg import delta_method_se as d
cov=np.diag([.1,.1])**2
f=lambda p: np.log(p[:1]-p[1:])
for g in (0,1e-17,5.6e-17,1e-15,1e-13,1e-11,1e-9,1e-7,1e-5):
    for b in (.3,1.,20.):
        p=np.array([b+g,b]); h=p[0]-p[1]
        with np.errstate(all="ignore"): print("log(a-b)",b,"%.3g"%h,"se",d(f,p,cov,True),"by hand",np.hypot(.1,.1)/h if h else None)
k=lambda p: np.sqrt(p[:1]-p[1:])
with np.errstate(all="ignore"): print("sqrt(a-b) at 0:",[d(k,np.array([b,b]),cov*s,True) for b in (.3,1,20.) for s in (1,1e-6)], "one", d(lambda p:np.sqrt(p-1),np.array([1.]),np.array([[1e-4]]),True))
from surpyval.univariate.parametric.fitters import windowed_check as w
x=np.array([4.,7,9,12,15,11]); y=[0,2,2,3,5,6]
for nm in ("Gamma","Beta","InverseGaussian","BirnbaumSaunders","Weibull","Gompertz","LogNormal","Normal","Gumbel","LogLogistic"):
    m=getattr(sp,nm).fit(x/20 if nm=="Beta" else x,tl=np.array(y)/(20 if nm=="Beta" else 1)); s=[]
    for W in (0,5,50,200,1000,1e4,1e5,1e6,4e7):
        w._WORK=W
        try: q=w.check_in_windows(m); s.append(q.status)
        except Exception as e: s.append(type(e).__name__)
    print(nm,s,q.why[:60])

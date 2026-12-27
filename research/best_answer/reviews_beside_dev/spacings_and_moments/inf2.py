"""One set of inf.py looked at closely: every interval between two crossings of the ages, with 400 points in each and a local search; the values in 50 digits."""
import sys; sys.path.insert(0,__file__.rsplit("/",1)[0]); import numpy as np,warnings,surpyval as sp,mpmath as mp; warnings.simplefilter("ignore")
from high import measure; from scipy.optimize import minimize_scalar
mp.mp.dps=50
r=np.random.default_rng([271226,5])
for i in range(100):
    n=int(r.choice([3,4,6])); Z=r.normal(size=n); y=np.log(r.weibull(1.5,n)*5)
x=np.exp(y); y=np.log(x); print("n",n)
def V(l):
    q,p=l.mean(),l.std(); l=(l-q)/p; m=sp.Gumbel.fit(l,how="MPS"); return float(measure("Gumbel",l,np.zeros(n),np.ones(n),m.params)),m.maximum
cr=np.sort([(y[a]-y[b])/(Z[b]-Z[a]) for a in range(n) for b in range(a)]); w=np.ptp(cr); E=np.r_[cr[0]-1e6*w,cr,cr[-1]+1e6*w]; best=[]
for a,b in zip(E,E[1:]):
    s=np.sin(np.linspace(.001,.999,400)*np.pi/2)**2
    t=a+(b-a)*s if b-a<1e5*w else (cr[0]-np.geomspace(1e-4,1e6,400)*w if a<cr[0] else cr[-1]+np.geomspace(1e-4,1e6,400)*w)
    v=np.array([V(y+q*Z)[0] for q in t]); k=int(v.argmax()); near=abs(t)<20*w; print("between",round(a,3),round(b,3),"best",v.max(),"at",t[k]); 
print("limits",V(Z),V(-Z)); m=sp.WeibullAFT.fit(x,Z,how="MPS"); print(m.maximum_check())
for q in(1e2,1e4,1e6,1e8): print(q,max(V(y+q*Z)[0],V(y-q*Z)[0]))

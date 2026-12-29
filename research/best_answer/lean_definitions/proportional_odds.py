"""The definitions of the Lean files for Theorems 16 to 31 of counts.rst against the package, on random rows."""
import numpy as np, warnings
from math import inf, log, exp
import surpyval as sp
from scipy.integrate import quad
from scipy.special import gammaln, gammainc
warnings.filterwarnings("ignore")
rng=np.random.default_rng(29122031)
# --- proportional odds of a DiscreteWeibull
w=0;k=0;bad={}
for rep in range(30):
    rows=[]
    for _ in range(10):
        z=(float(rng.normal()),float(rng.normal())); n=int(rng.integers(1,4)); kd=rng.choice(["x","x","l","r","i"]); a=int(rng.integers(1,9)); b=a+int(rng.integers(1,5))
        k0,k1,x,c={"x":(a-1,a,(a,a),0),"l":(0,a,(a,a),-1),"r":(a,inf,(a,a),1),"i":(a,b,(a,b),2)}[kd]
        rows.append((k0,k1,z,n,x,c))
    try: m=sp.PO(sp.DiscreteWeibull).fit(np.array([r[4] for r in rows],float),Z=np.array([r[2] for r in rows]),c=[r[5] for r in rows],n=[r[3] for r in rows])
    except Exception as ex: bad[str(ex)[:90]]=bad.get(str(ex)[:90],0)+1; continue
    p=np.asarray(m.params); al,be=p[0],p[1]; g=p[2:]
    def sv(t,q): return 0. if q==inf or exp(A)*q**be>700 else 1/(1+exp(-t)*np.expm1(exp(A)*q**be))
    A=log(-log(al))
    mine=sum(n*log(sv(np.dot(g,z),k0)-sv(np.dot(g,z),k1)) for k0,k1,z,n,_,_ in rows)
    got=m.log_likelihood if not callable(getattr(m,"log_likelihood",None)) else m.log_likelihood()
    w=max(w,abs(got-mine)/(1+abs(mine)));k+=1
print("PO DiscreteWeibull",k,"%.1e"%w,bad)

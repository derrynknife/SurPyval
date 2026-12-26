"""Is the 4e-10 the code's rule or my reference? A dense trapezoid of my own, and the code with finer steps."""
import numpy as np,mpmath as mp,sys
sys.argv=["x","1"]
src=open("cluster_integral.py").read().split("W=[]")[0]; exec(src)
from surpyval.recurrent import _nested_frailty_proof as nf
def dense(n,A,of,tc,ti,h=.002):
    a,b=1/tc,1/ti; y=np.arange(-120,12,h).astype(np.longdouble); t=0.
    from scipy.special import gammaln
    for c in np.unique(of):
        l=a*(y-np.exp(y))
        for m,x in zip(n[of==c],A[of==c]): l=l+m*y-(m+b)*np.log1p(np.exp(y)*x/b)
        t+=float(l.max()+np.log(np.exp(l-l.max()).sum()*h))+a*np.log(a)-gammaln(a)
    return t+sum(np.log1p(ti*np.arange(int(m))).sum() for m in n)
rng=np.random.default_rng(883); out=[]
for _ in range(60):
    N=int(rng.integers(1,5)); of=np.zeros(N,int); n=np.where(rng.random(N)<.3,0,rng.integers(0,40,N)).astype(float)
    A=np.maximum(n,.5)*np.exp(rng.normal(0,1.5,N)); tc,ti=np.exp(rng.uniform(-4,2,2))
    g=mine(fam(n,of),n,A,tc,ti); out.append((abs(g-dense(n,A,of,tc,ti)),float(abs(exact(n,A,of,tc,ti)-dense(n,A,of,tc,ti))),n.tolist(),A.tolist(),tc,ti))
out.sort(key=lambda z:-z[0])
for o in out[:6]: print("code-dense %.2e mpmath-dense %.2e"%o[:2],"n",o[2],"A",np.round(o[3],3),"var %.4g %.4g"%o[4:])
print("over 1e-11:",sum(o[0]>1e-11 for o in out),"of",len(out))
o=out[0]; n,A,of=np.array(o[2]),np.array(o[3]),np.zeros(len(o[2]),int)

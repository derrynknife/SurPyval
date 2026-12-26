"""Own likelihood (mpmath-free, Fractions not needed): Theorem 3 row by row, Corollary 1 (a), and
one sample that meets the hypotheses with a peak below beta1 (so they are not empty). Seed fixed: 20261227."""
import numpy as np, mpmath as mp
from scipy.optimize import minimize
mp.mp.dps=50
rng=np.random.default_rng(20261227)
def d2(kind,A,B,C,s):
    g=lambda w: mp.log(-mp.expm1(-w))
    def f(s):
        t=mp.e**s
        v=-t*A-g(t*C)
        return v+(s if kind=='x' else g(t*B))
    return mp.diff(f,s,2)
bad=0;n=0;yes=0
for _ in range(400):
    l,a,b,r=sorted(rng.uniform(0,10,4)); 
    if rng.random()<.4:l=0.
    k=rng.choice(['x','i','run','by'])
    if k=='x': b=a
    if k=='run': b=r
    if k=='by': a=l
    be=float(np.exp(rng.uniform(-1.5,1.5)))
    L,A,B,R=[mp.mpf(v)**be if v else mp.mpf(0) for v in(l,a,b,r)]
    rule=L+R<=A+B
    C=R-L
    vals=[d2('x' if k=='x' else 'i',A-L,B-A,C,mp.log(mp.mpf(10)**e/C)) for e in(-8,-6,-4,-2,-1,0,.5,1)]
    ok=all(v<0 for v in vals)
    n+=1;yes+=rule;bad+=(ok!=rule)
print('rows',n,'with the rule',yes,'disagree',bad)
# sample: exact failures, half in windows that end, one covariate
rng=np.random.default_rng(20261227)
z=np.repeat([0.,1.],12); x=10*rng.weibull(1.5,24)*np.exp(-.3*z)
r=np.where(np.arange(24)%2==0,np.inf,x*1.3)
b1=np.log(2)/np.log(1.3)
def nll(q):
    al,be,g=q;e=np.exp(al+g*z)
    v=al+g*z+np.log(be)+(be-1)*np.log(x)-e*x**be
    f=np.isfinite(r);v[f]-=np.log(-np.expm1(-e[f]*r[f]**be))
    return -v.sum()
def cur(be):
    o=minimize(lambda k:nll((k[0],be,k[1])),(-2*be,0.),method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-11,maxiter=9999));return -o.fun
bs=np.linspace(.3,b1,40);v=np.array([cur(b) for b in bs])
print('beta1',b1,'curve inner peaks at',[bs[i] for i in range(1,39) if v[i]>v[i-1] and v[i]>v[i+1]],v[0],v.max(),v[-1])

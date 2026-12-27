"""weibull_one_way.rst and one_way.py. Seed 24071, fixed first."""
import warnings;warnings.simplefilter('ignore')
import numpy as np, mpmath as mp, surpyval as sp
from surpyval.univariate.parametric.fitters import one_way as W
r=np.random.default_rng(24071);mp.mp.dps=50;f=mp.mpf
# Lemma 1 at random places, 50 digits
wa=wb=f(9)
for _ in range(60000):
    k=f(float(r.exponential(4))) if r.random()<.8 else f(float(r.uniform(0,60)));v=f(float(r.normal(0,4))) if r.random()<.5 else -1-2*k-f(float(r.exponential(4)))
    g=mp.exp(v)*(v**3+(1+2*k)*v*v-(8+6*k)*(v-1));h=f('3.64')+f('4.36')*k
    wa=min(wa,g-(1+k)*v-h);wb=min(wb,(g/(h*mp.exp(-2*min(k,8)))+f('.1')))
print('Lemma 1: least room (a)',mp.nstr(wa,5),'(b), in parts of h e^(-2 min)',mp.nstr(wb,5),flush=True)
def root(u,n,b):
    u=[f(float(x)) for x in u];n=[f(float(x)) for x in n]
    b=f(b)
    for _ in range(4):
        w=[c*mp.exp(b*x) for c,x in zip(n,u)];b-=mp.fsum(a*(b*x-1) for a,x in zip(w,u))/(b*mp.fsum(a*x*x for a,x in zip(w,u)))
    return b
# Theorems 2, 3: one step from places above the root, exact arithmetic
bad2=bad3=badp=0;steps=0;err=0;ev=[];nogood=0;fin=0
for t in range(1500):
    k=int(r.integers(2,6));m=int(r.integers(0,5));y=r.normal(0,np.exp(r.normal(0,1)),k)
    z=y.mean()-np.exp(r.uniform(-4,4,m))*np.exp(r.normal())*np.where(r.random(m)<.9,1,-.1)
    n=np.r_[np.ones(k),10.**r.uniform(-1,[1,3,7.6][t%3],m)]
    if n[k:].sum()>8.8e7*k:continue
    Y=np.r_[y,z];s=W.shapes_of(Y,np.arange(k+m)<k,n);b0=float(s.shape[0])
    if not np.isfinite(b0): nogood+=1;continue
    fin+=1;ev.append(int(s.evaluations[0]))
    c=mp.fsum(f(float(a)) for a in y)/k;u=[f(float(a))-c for a in Y];nn=[f(float(a)) for a in n];b=f(b0)
    P=lambda b,p:mp.fsum(c*mp.exp(b*x)*x**p for c,x in zip(nn,u))
    for _ in range(4):b-=(b*P(b,1)-P(b,0))/(b*P(b,2))
    err=max(err,abs(b0/b-1))
    kap=max(0.,.5*float(mp.log(mp.fsum(nn[k:])/(10*k)))) if m and mp.fsum(nn[k:])>0 else 0.
    kap=f(kap);a=abs(min(0,min(u)))
    for fac in(1.0001,1.05,1.3,2,5,30):
        q=b*f(fac);Z,U1,U2=P(q,0),P(q,1),P(q,2);p=q*U1-Z;rs=q*U2;steps+=1
        bad2+=not(b<=(q-p/(rs+kap*U1/Z*p))*(1+f(10)**-40)<q);bad3+=not(b<=(q-p/(rs+a*p))*(1+f(10)**-40)<q);badp+=(q-p/rs)<b*(1-f(10)**-30)
print('steps',steps,'| Theorem 2 passed',bad2,'| Theorem 3 passed',bad3,'| plain steps that passed',badp,'| shape against 50 digits',mp.nstr(err,3),'| solved',fin,'none',nogood,'| sums taken: median, 99%, most',np.median(ev),np.quantile(ev,.99),max(ev),flush=True)
# worked example
x=np.array([12,25,31,47,60.]);y=np.log(x);b=float(root(y-y.mean(),np.ones(5),2.24));print('example',mp.nstr(root(y-y.mean(),np.ones(5),2.24),14),(np.sum(x**b)/5)**(1/b))

"""A fit called verified that another coefficient beats: the interval at a rate of 0 is left out of the proof."""
import warnings,numpy as np,mpmath as mp,surpyval as sp
x=[.5,.5,8.3,6.3,3.3,1.1];z=[0.,1,0,0,0,1];n=[2,2,6,6,1,7];c=[0,0,1,1,0,0];age=[0,0,50,60,30,60]
RT=[0.,.01,.03,.1,.2,.3,.5,1.]
def ll(l0,l1,b):
    t=mp.mpf(0)
    for X,Z,N,C,A in zip(x,z,n,c,age):
        r=mp.exp(mp.mpf(b)*Z);p=mp.mpf(RT[A//10]);X=mp.mpf(X)
        t-=N*(p*X+r*(l0*min(X,1)+l1*max(X-1,0)))
        if C==0:t+=N*mp.log(p+r*(l0 if X<=1 else l1))
    return t
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    m=sp.ExcessHazard.fit(x,z,n=n,c=c,age=np.array(age,float),breaks=[1.],rate_table=sp.RateTable(RT,ages=np.arange(8)*10))
print(m.maximum,getattr(m,"maximum_gap",None),m.params,"log-likelihood",-m._neg_ll,"direct",mp.nstr(ll(*[mp.mpf(float(v)) for v in m.params]),10),[str(v.message)[:90] for v in w])
best=max(((ll(mp.mpf(a),mp.mpf(q),b),a,q,b) for b in np.arange(4,7,.25) for a in np.geomspace(1e-3,.1,15) for q in np.geomspace(1e-3,.1,25)),key=lambda v:v[0]);print("higher point: ll",mp.nstr(best[0],10),"rates",best[1],best[2],"coef",best[3])

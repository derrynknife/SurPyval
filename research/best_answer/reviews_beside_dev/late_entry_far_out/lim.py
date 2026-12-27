"""Part 3's LogNormalAFT: is there a limit as sigma runs off that nothing passes? The limit is a Pareto from the entry, with a rate a + b z."""
import numpy as np,surpyval as sp,warnings,mpmath as mp,time
from scipy.optimize import minimize
x=np.array([12.99,9.144,8.277,8.36,6.006,3.798,6.917,5.874,6.896,7.833,4.328,6.512,8.374,3.094,16.7,11.98,8.571,5.725,6.255,10.22,3.655,15.54,7.33,21.51])
Z=np.array([-0.279,-1.198,-0.496,0.611,0.364,-0.483,-0.083,0.281,0.607,-0.707,-0.449,0.304,-1.023,0.68,-0.853,0.829,-1.236,-0.483,0.225,0.052,1.328,-1.335,0.651,0.882]); c=np.array([1,-1,-1,-1]*6)
L=np.log(x/.4)
def par(p):
    t=p[0]+p[1]*Z
    return np.inf if (t<=0).any() else -(np.where(c==1,-t*L,np.log(-np.expm1(-t*L)))).sum()
b=min((minimize(par,s,method="Nelder-Mead",options=dict(xatol=1e-12,fatol=1e-13,maxiter=9999)) for s in([1,0],[1,.3],[.5,-.1])),key=lambda r:r.fun); print("limit (Pareto)",b.fun,b.x)
mp.mp.dps=60
def nll(mu,s,g):
    t=mp.mpf(0)
    for v,z,k in zip(x,Z,c):
        q=lambda a:mp.erfc((mp.log(mp.mpf(float(a)))-mu+g*z)/s/mp.sqrt(2))/2   # sign: a shorter life with g z
        r=q(v)/q(.4); t-=mp.log(r if k==1 else 1-r)
    return t
def prof(s):
    s=mp.mpf(s); f=lambda p:float(nll(mp.mpf(p[0])*s*s,s,mp.mpf(p[1])*s*s)-mp.mpf(b.fun)); r=min((minimize(f,q,method="Nelder-Mead",options=dict(xatol=1e-11,fatol=1e-13,maxiter=600)) for q in([-b.x[0],b.x[1]],[1/float(s)**2*2,0.])),key=lambda r:r.fun); return r.fun
for s in(.3,.6,1,2,4,10,100,1e4,1e8): print("sigma",s,"best neg_ll over the limit",prof(s))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); t=time.time(); m=sp.LogNormalAFT.fit(x,Z=Z[:,None],c=c,tl=.4); print(m.maximum,m.maximum_exists,m.neg_ll(),m.params,round(time.time()-t,1),[str(q.message)[:300] for q in w])

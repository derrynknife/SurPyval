import time,numpy as np,mpmath as mp
from surpyval.univariate.parametric import _expo_weibull_maximum as E
np.seterr(all='ignore'); mp.mp.dps=60; rng=np.random.default_rng(828); T=time.time(); w1=[]; n=0; bd=[]
def F(lam,z): return mp.exp(mp.exp(mp.mpf(lam))*mp.log(-mp.expm1(-mp.exp(z))))
while time.time()-T<35:
    lam=float(rng.choice([rng.uniform(-12,3),rng.uniform(3,100)])); w=float(rng.choice([rng.normal(0,3),rng.uniform(-40,60)])); h,zm=(float(q) for q in E._place(np.array(lam))); z=mp.mpf(w)/mp.mpf(h)+mp.mpf(zm)
    if z>6 or z<-1e4: continue
    s,f=E.LAW.tails(np.array([w]),np.array([lam])); mu=mp.exp(mp.mpf(lam)); lf=mu*(mp.log(-mp.expm1(-mp.exp(z))) if mp.exp(z)<60 else mp.log1p(-mp.exp(-mp.exp(z)))); ls=mp.log(-mp.expm1(lf)) if lf!=0 else None; n+=1
    for got,ex in ((f[0],lf),(s[0],ls)):
        if ex is None or abs(ex)<mp.mpf(10)**-290 or abs(ex)>1e300 or not np.isfinite(got): continue
        v=mp.exp(z); dens=mu*mp.exp((mu-1)*mp.log(-mp.expm1(-v))-v+z); sl=float(abs(dens/mp.exp(ex)/ex))*(abs(w)/h+abs(zm))*4.5e-16 if v<1e5 else 0
        w1.append((float(abs((mp.mpf(float(got))-ex)/ex))-sl,lam,w,float(ex),float(got)))
    # the bound beyond L against actual members with lam >= L
    L=float(rng.choice([15,20,30])); l2=L*float(rng.uniform(1,4)); ww=float(rng.uniform(-6,8)); Z=mp.log(mp.mpf(l2))+mp.mpf(ww)/l2; v=mp.exp(Z); M=mp.exp(mp.mpf(l2))
    lg=mp.mpf(l2)+(M-1)*mp.log1p(-mp.exp(-v))+Z-v-mp.log(mp.mpf(l2)); bd.append((float(lg-mp.mpf(float(E._BEYOND.log_g(np.array([ww]),np.array([L]))[0]))),L,l2,ww))
w1.sort(key=lambda q:-q[0]); bd.sort(key=lambda q:-q[0]); print(n,'tails: worst relative error',['%.1e'%q[0] for q in w1[:3]],w1[0][1:]); print('member density above the bound beyond L, at most',bd[:3])

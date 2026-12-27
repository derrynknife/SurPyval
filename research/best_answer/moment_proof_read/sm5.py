# the moments of 60 proven fits (seeds 0-59 fixed first), in 40 digits
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, mpmath as mp
mp.mp.dps=40; w1=w2=0
for seed in range(60):
    r=np.random.default_rng([78,seed]); n=int(r.integers(5,30)); Z=r.normal(size=(n,2))*np.exp(r.uniform(-2,2)); N=r.integers(1,4,n)
    x=np.exp(r.uniform(-5,5)+Z@(r.normal(size=2)/Z.std(0)*.4))*r.weibull(np.exp(r.uniform(-.5,2)),n)
    for nm,f in(("WA",sp.WeibullAFT),("WP",sp.WeibullPH),("LL",sp.AFT(sp.LogLogistic))):
        m=f.fit(x,Z,n=N,how="MOM"); assert m.maximum_check().status=="proven"
        a,b=[mp.mpf(float(v)) for v in m.params[:2]]; c=[mp.mpf(float(v))/(b if nm=="WP" else 1) for v in m.params[2:]]
        w=mp.pi/b; mean=a*(w/mp.sin(w) if nm=="LL" else mp.gamma(1+1/b)); V=(mp.tan(w)/w if nm=="LL" else mp.gamma(1+2/b)/mp.gamma(1+1/b)**2)-1
        R=[mp.mpf(float(xi))*mp.exp(sum(ci*mp.mpf(float(z)) for ci,z in zip(c,zz)))/mean for xi,zz in zip(x,Z)]; T=mp.mpf(int(N.sum()))
        e=max(abs(sum(int(k)*(q-1)*(mp.mpf(1) if j<0 else mp.mpf(float(zz[j]))/mp.mpf(float(Z[:,j].std()))) for k,q,zz in zip(N,R,Z)))/T for j in(-1,0,1)); v=abs(sum(int(k)*(q-1)**2 for k,q in zip(N,R))/T/V-1); w1=max(w1,float(e)); w2=max(w2,float(v))
print("equations off",w1,"variance off",w2)

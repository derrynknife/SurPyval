# the log chance of an interval against 50 digits, for ranges that straddle or end near the law's corner: claimed error against actual
import numpy as np,mpmath as mp,sys,time
from surpyval.univariate.parametric import _generalized_gamma_censored as G,_expo_weibull_maximum as E,_generalized_f_maximum as F
mp.mp.dps=50 if sys.argv[1]!="ew" else 700; np.seterr(all='ignore'); T0=time.time(); which=sys.argv[1]; rng=np.random.default_rng([31,len(which)]); res={}
def ggF(k,z): # chance of log G <= z
    g=mp.exp(z); return mp.gammainc(k,0,g,regularized=True) 
while time.time()-T0<45:
    if which=='gg':
        Q=float(rng.choice([.3,1.,2,4,8,16,40,100])); q=np.array([Q]); k=1/mp.mpf(Q)**2; wid=1/Q/(1+0*Q)
        # w=(log(G/k))/Q; corner at w=0; scale of w below it: Q; above it 1/Q
        w2=rng.normal(0,3)/Q if rng.random()<.7 else rng.normal(0,1)*Q*.3; w1=w2-10**rng.uniform(-3,.7)*Q
        z=lambda w:mp.mpf(Q)*mp.mpf(w)+mp.log(k); a,b=z(w1),z(w2); true=mp.log(mp.gammainc(k,mp.exp(a),mp.exp(b),regularized=True)); law=G._LAW; key=Q; dz=Q*(w2-w1)
    elif which=='ew':
        l=float(rng.choice([-12.,-8,-5,-3,-1,0,2,8])); q=np.array([l]); h,zm=(float(v) for v in E._place(np.array(l))); mu=mp.exp(mp.mpf(l))
        z2=rng.normal(0,1.5); z1=z2-10**rng.uniform(-3,.7)*max(1,np.exp(-l)); w1,w2=h*(z1-zm),h*(z2-zm)
        FF=lambda w:mp.exp(mu*mp.log(-mp.expm1(-mp.exp(mp.mpf(w)/mp.mpf(h)+mp.mpf(zm))))); true=mp.log(FF(w2)-FF(w1)); law=E.LAW; key=l; dz=z2-z1
    else:
        s=float(rng.choice([.8,.4,.1,.025,.006,.0015])); x=rng.normal(0,1.5); law=F._TwoShapes(s); q=np.array([x]); s1,s2,m,sd=(float(v[0]) for v in law._of(q)); 
        z2=rng.normal(0,1.5)/(s if rng.random()<.6 else 1); z1=z2-10**rng.uniform(-3,.7)/s; w1,w2=(z1-m)/sd,(z2-m)/sd; A,B=mp.mpf(s1),mp.mpf(s2)
        lb=mp.loggamma(A)+mp.loggamma(B)-mp.loggamma(A+B); low=lambda a,b,z:mp.exp(-a*mp.log1p(mp.exp(-z))-lb)*mp.hyp2f1(a,1-b,a+1,1/(1+mp.exp(-z)))/a; FF=lambda z:low(A,B,z) if z<0 else 1-low(B,A,-z)
        Z=lambda w:mp.mpf(m)+mp.mpf(sd)*mp.mpf(w); true=mp.log(FF(Z(w2))-FF(Z(w1))); key=s; dz=z2-z1
    if not mp.isfinite(true) or true.real<-600: continue
    got,err=law.between(np.array([w1]),np.array([w2]),q); half=.5*(w2-w1); st=max(abs(law.slope(np.array([w1]),q)[0]),abs(law.slope(np.array([w2]),q)[0])); nar=half*(1+st)<=1
    if not np.isfinite(got[0]): continue
    e=float(abs(mp.mpf(got[0])-true)); r=res.setdefault(('integral, range of z up to 3' if nar and dz<=3 else 'integral, wider' if nar else 'tails',),[0,0,0.,0.,None]); r[0]+=1; bad=e>err[0]*1.0001; r[1]+=bad
    if e>r[2]: r[2:]=[e,err[0],(w1,w2)]
for k in sorted(res): print(which,'%-28s tried %5d beyond the claimed error %4d worst %.2e where claimed %.1e at %s'%(*k,*res[k]))

# GeneralizedF: the log chances at the new head against 60 or more digits; error allowed is tail*(|log|+1), nan is a refusal
import numpy as np,mpmath as mp
from surpyval.univariate.parametric import _generalized_f_maximum as F
mp.mp.dps=60; W=[]; nan=0
def low(a,b,z):
    q=1/(1+mp.exp(-z)); lb=mp.loggamma(a)+mp.loggamma(b)-mp.loggamma(a+b); return mp.exp(a*mp.log(q)-lb)*mp.hyp2f1(a,1-b,a+1,q)/a
def tails(a,b,z):
    if z<0: f=low(a,b,z); return 1-f,f
    s=low(b,a,-z); return s,1-s
rng=np.random.default_rng(16); print('allowed',F._TwoShapes.tail,F._TwoShapes.floor)
for s in (3.,.8,.1,.0125,.003):
    for x in (-8.,-2.5,-1.5,.626,2.5,8.):
        L=F._TwoShapes(s); s1,s2,m,sd=(float(v) for v in L._of(np.array(x)))
        for z in np.r_[-37.,-30.,-5.,-.7,-1e-3,1e-3,.7,5.,30.,37.,rng.normal(0,15,8),rng.choice([-1,1],4)*10**rng.uniform(1.5,3.5,4)]:
            w=(z-m)/sd; S,Fz=L.tails(np.array([w]),np.array([x])); zz=mp.mpf(m)+mp.mpf(sd)*mp.mpf(w)
            # the shapes the code uses, as doubles
            for nm,got,t in zip('SF',(S[0],Fz[0]),tails(mp.mpf(s1),mp.mpf(s2),zz)):
                if np.isnan(got): nan+=1; continue
                l=mp.log(t); W.append((float(abs(got-l)/(abs(l)+1)),nm,s,x,z,float(l)))
W.sort(reverse=True); print('values',len(W),'refused',nan,'beyond the allowance',sum(w[0]>1e-11 for w in W)); [print('  %.1e  %s  s=%g logit p=%g z=%g log %.3g'%w) for w in W[:6]]

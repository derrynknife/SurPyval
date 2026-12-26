import numpy as np,mpmath as mp
from surpyval.univariate.parametric import _generalized_f_maximum as F
mp.mp.dps=80; W=[]
def tails(a,b,z): # by the series of the incomplete beta function from the nearer end
    a,b,z=mp.mpf(a),mp.mpf(b),mp.mpf(z); lb=mp.loggamma(a)+mp.loggamma(b)-mp.loggamma(a+b)
    low=lambda a,b,z:mp.exp(a*mp.log(1/(1+mp.exp(-z)))-lb)*mp.hyp2f1(a,1-b,a+1,1/(1+mp.exp(-z)))/a
    if z<0: f=low(a,b,z); return 1-f,f
    s=low(b,a,-z); return s,1-s
rng=np.random.default_rng(15)
for s in (.8,.1,.0125,.003):
    for x in (-1.5,.626,1.5):
        L=F._TwoShapes(s); s1,s2,m,sd=(float(v) for v in L._of(np.array(x)))
        for z in (-35.5,-33.,-30.,-20.,-5.,5.,20.,30.,33.,35.5,37.):
            w=(z-m)/sd; S,Fz=L.tails(np.array([w]),np.array([x])); zz=mp.mpf(m)+mp.mpf(sd)*mp.mpf(w); a,b=tails(mp.mpf(s)/(1+mp.exp(-mp.mpf(x))),mp.mpf(s)/(1+mp.exp(mp.mpf(x))),zz)
            W.append((float(abs(S[0]-mp.log(a))/abs(mp.log(a))),'S',s,x,z)); W.append((float(abs(Fz[0]-mp.log(b))/abs(mp.log(b))),'F',s,x,z))
W.sort(reverse=True); print('allowed',F._TwoShapes.tail); [print('  relative error of a log chance %.1e  %s  s=%g logit p=%g z=%g'%w) for w in W[:9]]; print('beyond the allowance',sum(w[0]>1e-11 for w in W),'of',len(W))

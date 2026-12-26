# the constants and formulas of the written argument, in 40 digits (a check of the algebra, not a proof)
import mpmath as mp, random
mp.mp.dps=40; random.seed(1)
k=mp.mpf(16); Q=mp.mpf(1)/4
f0=Q*mp.exp(k*mp.log(k)-k-mp.loggamma(k)); S0=mp.gammainc(k,k,regularized=True)
print('hazard at 0, Q=1/4:',f0/S0,' density at 0',f0,1/mp.sqrt(2*mp.pi))
# c'' in Q through the integral with phi(t)
phi=lambda t:(1/mp.expm1(t)-1/t+mp.mpf(1)/2)/t if t>mp.mpf('1e-6') else mp.mpf(1)/12-t*t/720
c=lambda q: mp.log(q)+(lambda k:k*mp.log(k)-k-mp.loggamma(k))(1/q**2)
for q in ('0.05','0.1','0.25','0.5'):
    q=mp.mpf(q); a=mp.diff(c,q,2); b=-mp.quad(lambda s:phi(q*q*s)*(4*s*s-6*s)*mp.exp(-s),[0,1.5,5,20,80]); print('c2',q,mp.nstr(a,15),mp.nstr(b,15),'bound',mp.nstr(-mp.mpf(1)/6+q**4/12,15), a<=-mp.mpf(1)/6+q**4/12)
# _right, _left and _centre against the means themselves
import importlib,numpy as np
G=importlib.import_module('surpyval.univariate.parametric._generalized_gamma_censored')
def mean(k,lo,hi):
    d=lambda g:mp.exp((k-1)*mp.log(g)-g-mp.loggamma(k)); w=lambda g:(k-g)**4/k**2*max(1,(k/g)**2)
    p=[lo,hi] if not lo<k<hi else [lo,k,hi]; m=mp.quad(d,p); return mp.quad(lambda g:d(g)*w(g),p)/m,m
worst=[0,0,0]
for _ in range(60):
    q=mp.mpf(random.uniform(.03,.25)); k=1/q**2; sd=mp.sqrt(k); far=k+60*sd+200
    g=k+random.uniform(0,6)*sd; m,p=mean(k,g,far); h=q*mp.exp(k*mp.log(g)-g-mp.loggamma(k))/p; worst[0]=max(worst[0],m/float(G._right(float(h),float(q))))
    g=k*mp.exp(-q*random.uniform(0,5)); m,p=mean(k,mp.mpf('1e-8'),g); h=q*mp.exp(k*mp.log(g)-g-mp.loggamma(k))/p; worst[1]=max(worst[1],m/float(G._left(float(h),float(q))))
    m=max(mean(k,k,far)[0],mean(k,mp.mpf('1e-8'),k)[0]); worst[2]=max(worst[2],m/float(G._centre(np.array(float(q)))))
print('mean / bound, at most: right, left, centre',[mp.nstr(v,6) for v in worst])

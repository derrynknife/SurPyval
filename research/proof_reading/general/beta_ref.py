import sys, numpy as np, mpmath as mp, warnings; warnings.simplefilter("ignore")
from surpyval.utils.enclosures import Iv; from surpyval.utils.enclosures_special import *; from surpyval.utils.box_proof import evaluate
mp.mp.dps=1500; X=float(sys.argv[1])
def f(a,b):
    x=mp.mpf(X); s=t=mp.mpf(1); k=0
    while t>mp.mpf(10)**-1400:
        t*=(a+b+k)*x/(a+1+k); s+=t; k+=1
    return a*mp.log(x)+b*mp.log(1-x)+mp.log(s)-mp.log(a)-mp.loggamma(a)-mp.loggamma(b)+mp.loggamma(a+b)
G=[1e-300,1e-160,3e-155,1e-120,.5,30.]; bad=n=0
for a in G:
    for b in G:
        A,B=mp.mpf(a),mp.mpf(b); h=A*mp.mpf(10)**-250; k=B*mp.mpf(10)**-250
        z=f(A,B); ap,am,bp,bm=f(A+h,B),f(A-h,B),f(A,B+k),f(A,B-k)
        T=[z,(ap-am)/2/h,(bp-bm)/2/k,(ap-2*z+am)/h**2,(bp-2*z+bm)/k**2]
        o=evaluate(lambda p:log_betainc(p[0],p[1],Iv(X)),np.array([[a,b]]),np.array([[a,b]]),2)
        R=[(o.value.lo[0],o.value.hi[0])]+[(o.slope.lo[0,i],o.slope.hi[0,i]) for i in (0,1)]+[(o.bend.lo[0,i,i],o.bend.hi[0,i,i]) for i in (0,1)]
        for q,((l,u),t) in enumerate(zip(R,T)):
            n+=1
            if not (mp.mpf(float(l))<=t<=mp.mpf(float(u))): bad+=1; print(X,a,b,"part",q,l,u,mp.nstr(t,8))
print("beta",X,"outside",bad,"of",n)

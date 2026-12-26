# A hair above each edge: the exact sign says "there is a best answer". What does the fit say? And a hair below.
import warnings,numpy as np,surpyval as sp,sys;warnings.simplefilter('ignore')
from fractions import Fraction as Q
from mpmath import mp,mpf;mp.dps=60
def fit(D,*a,**k):
    try:
        m=getattr(sp,D).fit(*a,**k);return f'fitted {m.maximum} exists={m.maximum_exists}'
    except Exception as e:return type(e).__name__+': '+str(e)[:110]
# 1 two distinct ages
for x in([1.,1+5e-13],[1e12,1e12+1,1e12+1],[1.,1+5e-12]):print('1 Weibull',x[-1]-x[0],'relative',(x[-1]-x[0])/x[0],'|',fit('Weibull',x))
print('1 Normal',fit('Normal',[1.,1+5e-13]),'|',fit('Logistic',[1.,1+5e-13]),fit('Logistic',[1.,1+4e-16*1]))
# 2 mean log ages of failed (u) above that of running (v): u1*u2 > v1*v2 exactly
for d in(+1,0,-1):
    v=[2.,8.];u=[1.,16.*(1+d*2.**-42)]
    s=Q(u[0])*Q(u[1])-Q(v[0])*Q(v[1])
    print('2 Weibull inspected, product difference',float(s),'|',fit('Weibull',u+v,c=[-1,-1,1,1]))
# 3 Exponential, a limited share, large counts: the youngest age's share below that over all
for f1,h1,f2,h2 in((10**7,10**7,10**7+4,10**7),(10**7,10**7,10**7-4,10**7),(50,50,51,50)):
    s=f1*(f1+h1+f2+h2)-(f1+f2)*(f1+h1)
    print('3 Exponential lfp',(f1,h1,f2,h2),'share1<overall:',s<0,'|',fit('Exponential',[1,1,2,2],c=[-1,1,-1,1],n=[f1,h1,f2,h2],lfp=True),'| DiscreteW',)
# (x counts from 1, as the package has it: 1, 2, 3 here are 0, 1, 2 in the usual form)
# 5 NegativeBinomial against a Poisson: 2 n0 n2 - n1^2 - 2 n1 n2 - 2 n2^2 > 0
import itertools
hit=None
for n2 in range(2_000_000,2_000_400):
    for n1 in range(100_000,100_060):
        t=n1*n1+2*n1*n2+2*n2*n2
        if t%2==0:
            n0=t//(2*n2)+1;dl=2*n0*n2-t
            if hit is None or dl<hit[0]:hit=(dl,n0,n1,n2)
dl,n0,n1,n2=hit
for k in(0,-1):
    e=2*(n0+k)*n2-n1*n1-2*n1*n2-2*n2*n2
    print('5 NegativeBinomial',(n0+k,n1,n2),'variance-mean sign',e,'relative',e/(2*n0*n2),'|',fit('NegativeBinomial',[1,2,3],n=[n0+k,n1,n2]))

import warnings,numpy as np,surpyval as sp;warnings.simplefilter('ignore')
from mpmath import mp,mpf;mp.dps=60
def fit(D,*a,**k):
    try:
        m=getattr(sp,D).fit(*a,**k);return f'fitted {m.maximum} exists={m.maximum_exists}'
    except Exception as e:return type(e).__name__+': '+str(e)[:150]
n=10**7
for D in('Exponential','Rayleigh'):
    for f1,h1,f2,h2 in((n,n+1,n+1,n+2),(n+1,n+2,n,n+1),(100,101,101,102)):
        N=f1+h1+f2+h2;print('3',D,'lfp',(f1,h1,f2,h2),'exact sign of overall less youngest:',(f1+f2)*(f1+h1)-f1*N,'|',fit(D,[1,1,2,2],c=[-1,1,-1,1],n=[f1,h1,f2,h2],lfp=True))
n1=2000;n2=(n1*n1+2)//2;n0=1+n1+n2
# (x counts from 1, as the package has it: 1, 2, 3 here are 0, 1, 2 in the usual form)
for k in(0,-1):print('5 NegativeBinomial',(n0+k,n1,n2),'sign',2*(n0+k)*n2-n1*n1-2*n1*n2-2*n2*n2,'|',fit('NegativeBinomial',[1,2,3],n=[n0+k,n1,n2]))
# 4 BirnbaumSaunders and InverseGaussian: exact + running, the slope at the edge by 60 digits. Bisect the running age for slope 0, then a hair on each side
def ig(xs,cs,ns):
    h=mp.findroot(lambda h:sum(n*(1/h-h/x) if c==0 else n*mp.exp(-h*h/(2*x))*mp.sqrt(2/(mp.pi*x))/mp.erf(h/mp.sqrt(2*x)) for x,c,n in zip(xs,cs,ns)),mpf(1.5))
    return sum(mpf(n) if c==0 else -n*mp.erfc(h/mp.sqrt(2*x))/mp.erf(h/mp.sqrt(2*x)) for x,c,n in zip(xs,cs,ns)),h
base=([1.,2.,3.],[0,0,0],[1,1,1])
def s(r):return ig([mpf(1),mpf(2),mpf(3),mpf(r)],[0,0,0,1],[1,1,1,5])[0]
lo,hi=1.0,200.0
print('IG slope at',lo,mp.nstr(s(lo),5),'at',hi,mp.nstr(s(hi),5))
if s(lo)*s(hi)<0:
    up=s(lo)>0
    for _ in range(60):
        m=(lo+hi)/2
        if m in(lo,hi):break
        if (s(m)>0)==up:lo=m
        else:hi=m
    pos=lo if up else hi;neg=hi if up else lo
    for r in(pos*(1-1e-11 if up else 1+1e-11),pos*(1-3e-13 if up else 1+3e-13),neg*(1+1e-12 if up else 1-1e-12)):
        print('4 InverseGaussian running 5 at',repr(r),'slope',mp.nstr(s(r),5),'|',fit('InverseGaussian',[1,2,3,r],c=[0,0,0,1],n=[1,1,1,5]))

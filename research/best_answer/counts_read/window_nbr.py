# all entries late (1,000 to 2,900): the log-likelihood's error against its allowance, 50 digits
import numpy as np,mpmath as mp,time
from surpyval.univariate.parametric import _negative_binomial_windows as W
mp.mp.dps=50; np.seterr(all='ignore'); T0=time.time(); rng=np.random.default_rng(555); out=[]
while time.time()-T0<50:
    e=np.sort(rng.integers(1000,2900,3)); f=e+rng.integers(0,6,3); l=np.where(rng.random(3)<.4,np.inf,f).astype(float); l[0]=f[0]; n=rng.integers(1,6,3).astype(float)
    mean=e[1]*np.exp(rng.normal(0,.3)); v=-10**rng.uniform(-1,1.4); u=float(np.log(mean*-np.expm1(v))); a,q=mp.exp(mp.mpf(u)),mp.exp(mp.mpf(v))
    R=W._Rows(f.astype(float),l,e.astype(float),np.full(3,np.inf),n)
    def S(e,i,j):
        t=mp.mpf(1); tot=mp.mpf(0); y=e
        while y<=j:
            if y>=i: tot+=t
            x=(a+q*y)/(y+1); t*=x; y+=1; m=max((a+q*y)/(y+1),q)
            if y>i and m<1 and np.isinf(j) and t/(1-m)<tot*mp.mpf(10)**-25: break
        return tot
    tr=sum(float(w)*(mp.log(S(int(c),int(b),d))-mp.log(S(int(c),int(c),np.inf))) for b,d,c,w in zip(f,l,e,n)); val,off=R.at(np.array([u]),np.array([v])); er=float(abs(mp.mpf(val[0])-tr)); out.append((er/off[0],er,off[0],u,v,e.tolist()))
out.sort(reverse=True); print(len(out),'beyond the allowance',sum(o[0]>1 for o in out),out[:3],'largest error',max(o[1] for o in out))

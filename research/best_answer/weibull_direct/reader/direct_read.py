"""direct_shape.py against 50 digits, and Theorem 7's number of looks. Seed 24078, fixed first."""
import warnings;warnings.simplefilter('ignore')
import numpy as np, mpmath as mp
from scipy.special import lambertw
from surpyval.univariate.parametric.fitters import direct_shape as W
r=np.random.default_rng(24078);mp.mp.dps=50;f=mp.mpf
for kind in('complete','lopsided','running','running to 1e7','running to 1e12','weights'):
    err=0;look=[];over=0;gaps=0;nan=0;off=0
    for t in range(700):
        k=int(r.integers(2,7));m=0;y=r.normal(0,np.exp(r.normal(0,1)),k);n=np.ones(k)
        if kind=='lopsided':n=10.**r.integers(0,8,k);y=np.where(r.random(k)<.4,y[0]+r.normal(0,.05,k),y)
        if kind=='weights':n=np.exp(r.normal(0,3,k))
        if kind[:3]=='run':
            m=int(r.integers(1,5));z=y.mean()-np.exp(r.uniform(-5,3,m))*np.where(r.random(m)<.85,1,-.05);y=np.r_[y,z];n=np.r_[n,10.**r.uniform(0,{'running':2}.get(kind,7 if kind[-1]=='7' else 12),m)]
        s=W.shapes_of(y,np.arange(k+m)<k,n);b=float(s.shape[0])
        if not np.isfinite(b):nan+=1;continue
        c=mp.fsum(f(float(a))*f(float(q)) for a,q in zip(n[:k],y[:k]))/mp.fsum(f(float(a)) for a in n[:k]);u=[f(float(a))-c for a in y];nn=[f(float(a)) for a in n];x=f(b)
        for _ in range(6):
            w=[a*mp.exp(x*(q-max(u))) for a,q in zip(nn,u)];x-=mp.fsum(a*(x*q-1) for a,q in zip(w,u))/(x*mp.fsum(a*q*q for a,q in zip(w,u)))
        e=float(abs(b/x-1));err=max(err,e);look.append(int(s.evaluations[0]));gaps=max(gaps,float(s.gap[0]))
        M=max(map(float,u));top=n[y==y.max()].sum();B=1+lambertw((n.sum()-top)/np.e/top).real;nu=n.sum()/n[:k].sum()
        over+=look[-1]>3+np.log2(128*nu*B*B)+np.log2(max(1,384*nu**2*B**3*np.log(B)))+6
    print(f'{kind:16s} worst error {err:.1e} largest gap {gaps:.1e} looks median {np.median(look):.0f} most {max(look)} above the number plus 6: {over} none {nan}',flush=True)

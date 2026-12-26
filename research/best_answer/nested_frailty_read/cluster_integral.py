"""The cluster integral of the code against mpmath, 30 digits; own form of the likelihood."""
import sys,time,numpy as np,mpmath as mp
from types import SimpleNamespace as NS
from surpyval.recurrent._nested_frailty_proof import Nested,_above_chord,_next_to_0
part=int(sys.argv[1]); rng=np.random.default_rng([881,part]); t0=time.time(); mp.mp.dps=30
def exact(n,A,of,tc,ti):
    tot=mp.mpf(0); a,b=1/mp.mpf(tc),1/mp.mpf(ti)
    for c in np.unique(of):
        nn,AA=n[of==c],A[of==c]
        def lg(y):
            v=mp.exp(y); s=a*mp.log(a)-mp.loggamma(a)+a*(y-v)
            for m,x in zip(nn,AA): s+=m*y-(m+b)*mp.log1p(v*mp.mpf(x)/b)
            return s
        d=lambda y: mp.diff(lg,y)
        lo,hi=mp.mpf(-400),mp.mpf(50)
        for _ in range(70):
            m=(lo+hi)/2
            if d(m)>0: lo=m
            else: hi=m
        y0=lo; h=1/mp.sqrt(-mp.diff(lg,y0,2)); top=lg(y0)
        L=y0; st=h
        while lg(L)-top>-75: L-=st; st*=1.3
        R=y0; st=h
        while lg(R)-top>-75: R+=st; st*=1.3
        pts=[L]+[y0+k*h for k in (-30,-12,-5,-2,0,2,5,12,30) if L<y0+k*h<R]+[R]
        tot+=top+mp.log(mp.quad(lambda y: mp.exp(lg(y)-top),pts))
        for m in nn: tot+=sum(mp.log(1+mp.mpf(ti)*k) for k in range(int(m)))
    return tot
def fam(n,of): return Nested(NS(n=n),of)
def mine(F,n,A,tc,ti):
    f=F.posterior(A[None],np.array([[tc,ti]]))
    return None if f is None else float(f.value[0])+sum(np.log1p(ti*np.arange(int(m))).sum() for m in n)
W=[];none=0;tot=0
while time.time()-t0<50:
    C=int(rng.integers(1,3)); of=np.repeat(np.arange(C),rng.integers(1,5,C)); N=of.size
    n=np.where(rng.random(N)<.3,0,np.floor(np.exp(rng.uniform(0,[2,4,6,3][part],N)))).astype(float)
    A=np.maximum(n,.5)*np.exp(rng.normal(0,1.5,N))
    tc,ti=np.exp(rng.uniform(*[(-9,1),(-4,5),(-6,3),(1,9)][part],2)); tot+=1
    g=mine(fam(n,of),n,A,tc,ti)
    if g is None or not np.isfinite(g): none+=1; continue
    e=float(exact(n,A,of,tc,ti)-mp.mpf(g)); W.append((abs(e)/C,tc,ti,n.tolist(),abs(g)))
W.sort(key=lambda z:-z[0]); print("part",part,"points",tot,"none",none,"max err per cluster",W[0],W[1][:3])

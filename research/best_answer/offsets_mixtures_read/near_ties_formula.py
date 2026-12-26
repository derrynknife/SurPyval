import sys; SEED,T0=int(sys.argv[1]),float(sys.argv[2]); sys.argv=['x',str(SEED),'0','x']
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'inverse_gaussian_formula.py')).read().split("c={}; mx=0")[0])
from surpyval.univariate.parametric.fitters import offset_formula as of
mp.mp.dps=60; np.seterr(all='ignore')
def signs(X,W,name):
    N=mp.fsum(W); f=min(X); U=max(X)-f; out=[]
    for k in range(-8*8,15*8):
        v=U*mp.mpf(10)**(-mp.mpf(k)/8); w=[a-f+v for a in X]
        A=mp.fsum(a*b for a,b in zip(w,W))/N; R=mp.fsum(b/a for a,b in zip(w,W))/N; H=1/R
        if name=='Gamma':
            D=mp.log(A)-mp.fsum(b*mp.log(a) for a,b in zip(w,W))/N; t=1-H/A; out.append(D>-mp.log(t)-mp.digamma(1/t))
        else:
            R2=mp.fsum(b/a**2 for a,b in zip(w,W))/N; r=R-1/A; out.append((R2-1/A**2)*(-1)/r/2*1+1.5*R>0)   # dP/dg
    return out
c={}; t0=time.time()
def add(k): c[k]=c.get(k,0)+1
while time.time()-t0<T0:
    m=int(rng.choice([4,6,9,20])); x=rng.weibull(rng.choice([.7,1.5,3.5,6.]),m)*10; x-=x.min(); n=rng.integers(1,60,m).astype(float); n[x==0]=rng.integers(1,4)
    j=int(rng.integers(0,3)); idx=rng.permutation(np.flatnonzero(x>0))[:j]; x[idx]=10.**rng.uniform(-13,-1,j)
    base=float(rng.choice([0,0,5,1.7e9])); x=x+base
    if np.ptp(x)==0: continue
    d=sp.SurpyvalData(x,n=n.astype(int)); X=[mp.mpf(float(v)) for v in x]; W=[mp.mpf(int(v)) for v in n]
    for nm in('Gamma','InverseGaussian'):
        fo=formula_peak(getattr(sp,nm),d); add((nm,None if fo is None else fo.peaks))
        r=of._ages_of(getattr(sp,nm),d)
        if r is not None:
            F=of._Slope(r[0],nm=='Gamma'); lo=rng.random(20); h=10.**rng.uniform(-6,-1,20)*(1-lo); a,b=F.bend(lo,lo+h)
            for _ in range(4):
                p=lo+h*rng.random(20); q=lo+h*rng.random(20); g=abs(p-q)>1e-3*h; P,Z=F.at(p);Q,Z2=F.at(q); s=(P-Q)/(p-q); tol=1e-11*(Z+Z2)/abs(p-q)+1e-9*(abs(a)+abs(b)); add('bend')
                if np.any(g&((s<a-tol)|(s>b+tol))): print('BEND',nm,x.tolist(),n.tolist())
        if fo is None: continue
        s=signs(X,W,nm); pk=sum(1 for u,v in zip(s,s[1:]) if u and not v)
        if pk!=fo.peaks: print('PEAKS',nm,fo.peaks,pk,x.tolist(),n.tolist(),fo)
print(SEED,c)

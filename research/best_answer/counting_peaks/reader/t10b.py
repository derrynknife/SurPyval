"""Theorem 10b by numbers of my own, and z_J over a piece. Seed 20261229."""
import mpmath as mp, numpy as np
mp.mp.dps=40; rng=np.random.default_rng(20261229)
chi=lambda v:1-(v/2/mp.sinh(v/2))**2
bad=[0,0,0];used=0;n0=0
for _ in range(1500):
    m=rng.integers(2,7);b=float(np.exp(rng.uniform(-1,1)));th=float(np.exp(rng.uniform(-3,1)))
    R=[]
    for _ in range(m):
        l,a,e,r=np.sort(rng.uniform(-2,1,4));u=rng.random(3)
        if u[0]<.5:l=-mp.inf
        if u[1]<.5:r=mp.inf
        x=False
        if u[2]<.4:x=True;e=a
        elif u[2]<.7:e=r
        if (not x) and a==l and e==r: continue
        R.append((l,a,e,r,x,int(rng.integers(1,4))))
    H=lambda p,q:mp.inf if q==mp.inf else th*(mp.e**(b*q)-(0 if p==-mp.inf else mp.e**(b*p)))
    def L(x):
        v=mp.mpf(0)
        for l,a,e,r,ex,n in R:
            z0,z1,z2=H(l,a),H(a,e) if not ex else None,H(l,r)
            v-=n*x*z0
            v+=n*mp.log(x) if ex else (0 if z1==mp.inf else n*mp.log(-mp.expm1(-x*z1)))
            v-=0 if z2==mp.inf else n*mp.log(-mp.expm1(-x*z2))
        return v
    if not R: continue
    P=[(n,H(a,e)) for l,a,e,r,ex,n in R if not ex and e!=mp.inf]; Q=[(n,H(l,r)) for l,a,e,r,ex,n in R if r!=mp.inf]
    N=sum(n for *_,ex,n in R if ex)+sum(n for n,_ in P)-sum(n for n,_ in Q)
    bad[0]+=N<0
    bend=lambda x:(N+sum(n*chi(x*z) for n,z in Q)-sum(n*chi(x*z) for n,z in P))/x**2
    x=mp.mpf(rng.uniform(.3,2)); d=-mp.diff(L,x,2); bad[1]+=abs(d-bend(x))>1e-12*(1+abs(d))
    f=mp.mpf(float(rng.choice([.1,.3,.7,1.])))
    mu=(N+sum(n*chi((1+f)*z) for n,z in Q))/(1+f)**2-sum(n*(z*z/12 if f==1 else min(chi((1-f)*z)/(1-f)**2,z*z/12)) for n,z in P)
    for t in np.linspace(-.999,1,9): bad[1]+=bend(1+f*t)<mu-1e-20
    S=mp.diff(L,1)
    xs=[mp.mpf(10)**e for e in np.linspace(-8,3,60)]+[1+f*mp.mpf(t) for t in np.linspace(-.99,1,40)]
    gain=max(L(x) for x in xs)-L(1);n0+=1
    if mu>0 and abs(S)<=f*mu: used+=1;bad[2]+=gain>S*S/2/mu+1e-15
    if S<=0: bad[2]+=gain>-S+1e-15
print('samples',n0,'where the bound applies',used,'N<0, bend, gain broken',bad)
z=lambda b:4. if b==0 else (np.exp(b)-np.exp(-3*b))/b
print('stretch y in (-3,1], theta 1: z at b=0.1,0.6,2:',z(.1),z(.6),z(2.))

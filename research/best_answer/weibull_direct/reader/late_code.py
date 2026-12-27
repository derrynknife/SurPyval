"""direct_shape.py with late entry against 60 digits. Seed 94001, fixed first."""
import warnings;warnings.simplefilter('ignore')
import numpy as np, mpmath as mp
from surpyval.univariate.parametric.fitters import direct_shape as W
r=np.random.default_rng(94001);mp.mp.dps=60;f=mp.mpf
def J(l,u,b,p):
    if abs(b)<f(10)**-18:return (u**(p+1)-l**(p+1))/(p+1)
    def A(t):
        s=f(0);c=f(1)
        for i in range(p+1):s+=(-1)**i*c*t**(p-i)/b**(i+1);c*=p-i
        return s*mp.exp(b*t)
    return A(u)-(0 if l is None else A(l))
def FV(w,b):
    I=[mp.fsum(n*J(l,u,b,p) for l,u,n in w) for p in(0,1,2)];m=I[1]/I[0];return m,I[2]/I[0]-m*m,I[0]
for kind in('some late','all late','short','few from the start','Gompertz scale','Gompertz short','nearly flat'):
    es=eq=0;look=[];nan=0;bad=0;gp=0;N=0
    for t in range(170):
        k=int(r.integers(2,8));any_=kind[:4]=='Gomp' or kind=='nearly flat';y=r.normal(0,np.exp(r.normal(0,.7)),k);L=np.exp(r.normal(0,1.2,k));n=r.integers(1,5,k).astype(float)
        if kind=='some late':L[r.random(k)<.5]=np.inf;L[0]=np.inf
        if kind in('short','Gompertz short'):L=np.exp(r.uniform(-16,-3,k))
        if kind=='few from the start':L[0]=np.inf;n[1:]=np.round(10**r.uniform(1,7,k-1))
        F=r.random(k)<.6;F[int(r.integers(0,k))]=True
        if kind=='nearly flat':L=np.full(k,5.);y=np.where(F,y*.001,y);y[F]+=((n*(y-2.5)).sum()/n.sum()-(n[F]*y[F]).sum()/n[F].sum())+r.normal(0,1e-6)
        s=W.shapes_of(y,F,n,L,any_);b=float(s.shape[0])
        c=mp.fsum(f(a)*f(q) for a,q in zip(n[F].tolist(),y[F].tolist()))/mp.fsum(map(f,n[F].tolist()));w=[(None if np.isinf(l) else f(a)-c-f(l),f(a)-c,f(q)) for a,l,q in zip(y.tolist(),L.tolist(),n.tolist())]
        M=max(q[1] for q in w);late=all(q[0] is not None for q in w);lo=min(q[0] for q in w if q[0] is not None) if not all(q[0] is None for q in w) else None
        F0=FV(w,f(0))[0] if late else None
        has=M>1e-12 and (any_ and lo<-1e-12 or not late or F0<0)
        if not np.isfinite(b):nan+=1;bad+=has;continue
        bad+=not has;N+=1;x=f(b)
        for _ in range(5):
            m,v,_i=FV(w,x);x-=m/v
        se=1/mp.sqrt(mp.fsum(map(f,n[F].tolist()))*FV(w,x)[1]);es=max(es,float(abs(b-x)/se));eq=max(eq,float(abs(b/x-1)));look.append(int(s.evaluations[0]))
        gain=mp.fsum(map(f,n[F].tolist()))*(mp.log(FV(w,f(b))[2])-mp.log(FV(w,x)[2]));gp+=gain>float(s.gap[0])*(1+1e-6)+1e-24
    print(f'{kind:20s} {N} solved, none {nan}, wrong on whether there is one {bad} | worst off {es:.1e} standard errors, {eq:.1e} of itself | looks median {np.median(look):.0f} most {max(look)} | above its gap {gp}',flush=True)

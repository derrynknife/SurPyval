"""The model with late entry written afresh, and random data."""
import numpy as np
from scipy.optimize import minimize
def base(kind,shape,lam,x):
    """log-free h0, H0; Weibull: lam = H0(last); Gompertz: shape = a, any sign."""
    if kind=="W": return shape*lam*x**(shape-1),lam*x**shape
    if abs(shape)<1e-12: return lam*np.ones_like(x),lam*x
    return lam*np.exp(shape*x),lam*np.expm1(shape*x)/shape
def ll(kind,shape,lam,b,D):
    x,e,c,n,Z=D; g=Z@np.atleast_1d(b)
    with np.errstate(all="ignore"):
        h,H=base(kind,shape,lam,x); _,He=base(kind,shape,lam,e); He=np.where(e>0,He,0.)
        way=-np.log1p(-(x-e)/x)   # log(x/e); the loss without cancelling
        loss=np.where(e>0,H*-np.expm1(-shape*way) if kind=="W" else (lam*(x-e) if abs(shape)<1e-12 else lam*np.exp(shape*x)*-np.expm1(-shape*(x-e))/shape),H)
        h=h+g; Kx,Ke=H+x*g,He+e*g
        tol=1e-12*(np.abs(g)*x+H)
        if not (np.all(h>=0) and np.all(Kx>=-tol) and np.all(Ke>=-tol)): return -np.inf
        v=float(np.sum(n[c==0]*np.log(h[c==0]))-np.sum(n*(loss+(x-e)*g)))
    return v if np.isfinite(v) else -np.inf
KINDS=["plain","all late","some late","after","alike","one failure","tiny","huge","two","weights","near exit"]
def data(seed,i,kind):
    r=np.random.default_rng([seed,i,KINDS.index(kind)]); n=int(r.integers(5,13)); p=2 if kind=="two" else 1
    x=np.round(6*r.weibull(r.choice([.7,1.5,3]),n)+.05,3); c=(r.random(n)<.35).astype(int); c[np.argmin(x)]=0
    Z=np.round(r.normal(size=(n,p)),2) if p==2 or r.random()<.5 else r.choice([-1.,0.,1.],n)[:,None]
    e=np.round(x*r.uniform(0,.9,n),4)
    if kind in("plain","some late","two","weights"): e=np.where(r.random(n)<.5,0,e)
    if kind=="plain": e[:]=0; e[0]=x[0]/2
    if kind=="alike": x[:]=5.; e=np.round(r.uniform(.1,4.5,n),2); x[-2:]=7.; c[:]=0; c[-2:]=1
    if kind=="one failure": c[:]=1; c[int(np.argsort(x)[n//2])]=0
    if kind=="near exit": e=x*(1-1e-7)
    if kind=="after":
        k=int(np.argmax(x)); c[k]=1; o=np.delete(x,k).max(); x[k]=o+3; e[k]=o+1; Z[k]=0
    w=np.round(r.uniform(.3,3,n),2) if kind=="weights" else np.ones(n)
    s={"tiny":1e-6,"huge":1e6}.get(kind,1.); x,e=x*s,e*s
    if not np.any(Z): Z[0]=1.
    return x,e,c,w,Z
def point(kind,D,r,shape,sharp):
    """A member of that shape: near the limits, near the best, or anywhere."""
    x,e,c,n,Z=D; last=x.max(); h0,H0=base(kind,shape,1.,x); p=Z.shape[1]
    if kind=="W": lam=np.exp(r.normal(0,2))/last**shape
    else: lam=np.exp(r.normal(0,2))*(c==0).sum()/max(np.sum(H0),1e-300)
    d=r.normal(size=p); g=Z@d; h,H=base(kind,shape,lam,x); _,He=base(kind,shape,lam,e)
    with np.errstate(all="ignore"):
        lim=np.r_[np.where(g<0,-h/g,np.inf),np.where((g<0)&(e>0),-He/(e*g),np.inf),np.where(g<0,-H/(x*g),np.inf)]
    room=np.nanmin(lim); room=room if np.isfinite(room) else 5*np.max(h)/np.max(np.abs(g)+1e-9)
    return lam,d*room*(1-10**r.uniform(-9,0) if sharp else r.random())
def best(kind,shape,D,tries=3,r=None):
    """The best scale and coefficients at a shape, by Nelder-Mead from members (a floor of the height)."""
    out=(-np.inf,None)
    for _ in range(tries):
        lam,b=point(kind,D,r,shape,False)
        f=lambda q:-ll(kind,shape,np.exp(q[0]),q[1:]*np.exp(q[0]),D)
        if not np.isfinite(f(np.r_[np.log(lam),b/lam])): continue
        o=minimize(f,np.r_[np.log(lam),b/lam],method="Nelder-Mead",options=dict(maxiter=1500,xatol=1e-9,fatol=1e-10))
        if -o.fun>out[0]: out=(-o.fun,(np.exp(o.x[0]),o.x[1:]*np.exp(o.x[0])))
    return out

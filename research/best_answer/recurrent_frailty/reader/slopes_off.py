# level_planes: (1) heights with slopes put off by as much as they allow for, against the true highest at that variance; (2) the actual error of slopes, in standard errors, by law and size
import sys,time,numpy as np,mpmath as mp,collections
from surpyval.utils import frailty_proof as f
np.seterr(all="ignore"); rng=np.random.default_rng([6,int(sys.argv[1])]); t0=time.time(); n=low=none=neg=0; near=np.inf
def data(G,rate):
    m=rng.poisson(rate*rng.gamma(1,1,G)).astype(float); m[0]+=2; T=rng.uniform(.5,1,G); v=np.concatenate([np.log(t*rng.random(int(k))) for t,k in zip(T,m)]); 
    return f.Histories(np.array([m.sum(),v.sum()]),m,f.Windows(np.full(G,-np.inf),np.log(T),np.column_stack([np.ones(G),np.zeros(G)]),np.ones(G,int),np.arange(G))),T,v
while time.time()-t0<25:
    h,T,v=data(int(rng.integers(2,30)),float(rng.choice([1,5,40]))); F=[f.Gamma,f.LogNormal,f.InverseGaussian][n%3](h); th=np.array([[float(np.exp(rng.normal()*2))]]); 
    b=f.best_points(h,F.value,F.slopes,np.array([[0.,1.]]),th)
    if b is None: none+=1; continue
    phi,val,g,S=b; n+=1; q=phi+np.einsum("kij,kj->ki",S,rng.normal(size=(1,2))*rng.choice([1e-5,1e-4,3e-4])); P=h.at(q); vq=F.value(P,th)[0]; gq,mi=F.slopes(P,th); R,_=f._roots(mi); inv=np.linalg.inv(R[0].T)
    sizes=iter([s for s in f.SIZES]); 
    def slope(at,t):
        # every slope off by .25 * size / d standard errors, at the first size
        G,_2=F.slopes(h.at(at),t)[0],np.zeros((len(at),0)); u=rng.normal(size=G.shape); u/=np.linalg.norm(u,axis=1)[:,None]; return G+(.249*f.SIZES[0]/2*u)@inv.T,_2
    u=rng.normal(size=2); u/=np.linalg.norm(u); out=f.level_planes(slope,q,th,gq+(.249*f.SIZES[0]/2*u)@inv.T,R)
    if out is None: neg+=1; continue
    true=val[0]-vq; near=min(near,out[0][0]-true); low+=out[0][0]<true-1e-13*(1+abs(vq))
print(sys.argv[1],"heights",n,"without",neg,"no best",none,"below the true highest",low,"least margin",near)
mp.mp.dps=40
def slopemp(law,h,T,v,phi,th):
    a,b=map(mp.mpf,map(float,phi)); th=mp.mpf(float(th)); s=[mp.fsum([1]*int(h.n.sum())),mp.fsum(map(mp.mpf,map(float,v)))]
    # float copies of the package's own sums
    s=[mp.mpf(float(z)) for z in h.S]
    for k,t in zip(h.n,T):
        lt=mp.mpf(float(np.log(t))); A=mp.exp(a+b*lt)/b; k=int(k)
        if law is f.Gamma: E=(k+1/th)/(A+1/th)
        else:
            c=(lambda w:w*w/2/th) if law is f.LogNormal else (lambda w:w/2+(mp.cosh(w)-1)/th)
            g=lambda w:k*w-A*mp.exp(w)-c(w); w=mp.mpf(0)
            for _ in range(80):
                d1=k-A*mp.exp(w)-(w/th if law is f.LogNormal else mp.mpf(1)/2+mp.sinh(w)/th); d2=-A*mp.exp(w)-(1/th if law is f.LogNormal else mp.cosh(w)/th); st=max(-2,min(2,-d1/d2)); w+=st
                if abs(st)<1e-30: break
            sd=1/mp.sqrt(-d2); hh=min(sd/6,mp.mpf(1)/16); top=g(w); N=D=mp.mpf(0)
            for sg in(1,-1):
                j=0 if sg==1 else 1
                while True:
                    x=w+sg*j*hh; q=mp.exp(g(x)-top); D+=q; N+=q*mp.exp(x); j+=1
                    if q<mp.mpf(10)**-32: break
            E=N/D
        s[0]-=E*A; s[1]-=E*A*(lt-1/b)
    return s
res=collections.defaultdict(list)
while time.time()-t0<50:
    for G,rate in((10,5.),(60,5.),(60,60.)):
        h,T,v=data(G,rate)
        for law in(f.Gamma,f.LogNormal,f.InverseGaussian):
            F=law(h); th=np.array([[float(np.exp(rng.normal()))]]); b=f.best_points(h,F.value,F.slopes,np.array([[0.,1.]]),th)
            if b is None: continue
            phi,_,g,R=b; q=phi+1e-4*R[0][:,0]; g=F.slopes(h.at(q),th)[0][0]; t=slopemp(law,h,T,v,q[0],th[0,0]); e=np.array([float(mp.mpf(float(a))-z) for a,z in zip(g,t)]); res[law.__name__,G,rate].append(np.linalg.norm(R[0].T@e))
for k,z in sorted(res.items()): print(k,len(z),"slope error, in standard errors, most:",max(z))

"""Likelihood-ratio bounds of the survival at an age, along the peak in hand."""
import sys;sys.path.insert(0,sys.path[0])
from ends import *
from peaks import peaks
from scipy.special import betainc
import time
def ll(x,p):
    a,b=np.exp(p[:2]);lo,hi=x.min(),x.max();A=lo-np.exp(p[2]);B=hi+np.exp(p[3]);w=B-A;n=x.size
    s=np.log((x-A)/w).sum();t=np.log((B-x)/w).sum()
    f=(a-1)*s+(b-1)*t+n*(gammaln(a+b)-gammaln(a)-gammaln(b)-np.log(w))
    g=np.array([a*(s+n*(ps(a+b)-ps(a))),b*(t+n*(ps(a+b)-ps(b))),0.,0.])
    ga=-(a-1)*(1/(x-A)).sum()+n*(a+b-1)/w; gb=(b-1)*(1/(B-x)).sum()-n*(a+b-1)/w
    g[2]=-(lo-A)*ga; g[3]=(B-hi)*gb
    return f,g
def sf(x,p,at):
    a,b=np.exp(p[:2]);A=x.min()-np.exp(p[2]);B=x.max()+np.exp(p[3])
    q=betainc(b,a,(B-at)/(B-A)); return np.log(q/(1-q))
def num(f,p,h=1e-5):
    return np.array([(f(p+h*e)-f(p-h*e))/(2*h) for e in np.eye(4)]).T
def grad_sf(x,p,at): return num(lambda q:sf(x,q,at),p)
def solve(x,at,p,lam,L0,sgn):
    for it in range(12):
        fl,gl=ll(x,p);gs=grad_sf(x,p,at);F=np.r_[sgn*lam*gs+gl,fl-L0]
        Hl=num(lambda q:ll(x,q)[1],p);Hs=num(lambda q:grad_sf(x,q,at),p,1e-4);Hs=(Hs+Hs.T)/2;Hl=(Hl+Hl.T)/2
        K=Hl+sgn*lam*Hs
        J=np.zeros((5,5));J[:4,:4]=K;J[:4,4]=sgn*gs;J[4,:4]=gl
        st=np.linalg.solve(J,-F);m=np.max(np.abs(st[:4]))
        if m>2 or not np.isfinite(m): return None
        p=p+st[:4];lam+=st[4]
        if m<1e-8:
            Q=np.linalg.svd(gl[None])[2][1:]            # highest on the level curve: K negative across
            top=np.linalg.eigvalsh(Q@K@Q.T).max()
            return p,lam,top
    return None
def bounds(x,at,peak,c=1.9207294103470604):
    p0=np.log([peak[3][0],peak[3][1],x.min()-peak[0],peak[1]-x.max()]).astype(float)
    f0,_=ll(x,p0);H=num(lambda q:ll(x,q)[1],p0);H=(H+H.T)/2;g=grad_sf(x,p0,at);V=np.linalg.inv(-H);sd=np.sqrt(g@V@g);R=np.sqrt(2*c);out=[]
    for sgn in(-1,1):
        r,h=0.,R/6;hist=[(0.,p0,None)];why=""
        while r<R-1e-12:
            q=min(R,r+h)
            if len(hist)==1: s=(p0+sgn*q*V@g/sd,q/sd)
            elif len(hist)==2:
                r1,p1,l1=hist[1];s=(p0+(p1-p0)*q/r1,l1*q/r1)
            else:
                (ra,pa,la),(rb,pb,lb)=hist[-2:];w=(q-ra)/(rb-ra);s=(pa+w*(pb-pa),la+w*(lb-la))
            z=solve(x,at,s[0],s[1],f0-q*q/2,sgn)
            if z is None or z[2]>=0 or z[1]<=0 or np.max(np.abs(z[0]-s[0]))>.7:
                h/=2
                if h<R/3000: why="ends at drop %.3f shapes %s"%(r*r/2,np.round(np.exp(hist[-1][1]),4)); break
                continue
            hist.append((q,z[0],z[1]));r=q;h=min(h*1.5,R/4)
        u=sf(x,hist[-1][1],at);out.append((1/(1+np.exp(-u)) if not why else None,why or np.round(np.exp(hist[-1][1]),4),len(hist)))
    return out
if __name__=="__main__":
    rng=np.random.default_rng([20261241,0]); x=2+8*rng.beta(2.5,3.5,40);at=float(np.median(x))
    o,l=peaks(x);t=time.perf_counter();print(bounds(x,at,o[0]),time.perf_counter()-t)
    import collections
    for n in(40,100,300,1000):
        C=collections.Counter();T=0;k=0
        for s in range(40):
            x=2+8*np.random.default_rng([5,n,s]).beta(3,4,n);o,l=peaks(x)
            if not o: C["no peak"]+=1;continue
            at=float(np.median(x));t=time.perf_counter()
            for q in bounds(x,at,max(o,key=lambda q:q[2])):C["ok" if q[0] else "path ends"]+=1
            T+=time.perf_counter()-t;k+=1
        print(n,dict(C),"%.3fs both"%(T/k),flush=True)

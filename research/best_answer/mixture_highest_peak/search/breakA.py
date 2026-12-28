# try to find a peak with b*(gap at the failure that the part sits on) above the limit
import numpy as np,time,sys
from scipy.optimize import minimize
np.seterr(all="ignore")
def parts(p,y,run):
    e=p[0]; a=p[[1,3]]; lb=p[[2,4]]; b=np.exp(lb); z=b[:,None]*(y-a[:,None]); x=np.exp(np.minimum(z,700))
    lw=np.array([-np.logaddexp(0,-e),-np.logaddexp(0,e)]); lq=lw[:,None]+np.where(run,-x,lb[:,None]+z-x); lf=np.logaddexp(lq[0],lq[1]); return z,x,lf,np.exp(lq-lf),b,lw
def fg(p,y,n,run):
    z,x,lf,r,b,lw=parts(p,y,run); w=np.exp(lw)
    dc=np.where(run,x,x-1); G=np.array([(n*(r[0]-w[0])).sum(),*[v for k in(0,1) for v in((n*r[k]*dc[k]).sum()*b[k],(n*r[k]*np.where(run[None],-z*x,1+z-z*x)[k]).sum())]])
    f=-(n*lf).sum(); return (f,-G) if np.isfinite(f) and np.all(np.isfinite(G)) else (1e300,np.zeros(5))
def hess(p,y,n,run):
    H=np.zeros((5,5)); h=1e-5*np.array([1,1/np.exp(p[2]),1,1/np.exp(p[4]),1])
    for j in range(5):
        d=np.zeros(5); d[j]=h[j]; H[j]=(fg(p+d,y,n,run)[1]-fg(p-d,y,n,run)[1])/(2*h[j])
    s=np.array([1,1/np.exp(p[2]),1,1/np.exp(p[4]),1]); H=H*np.outer(s,s); return (H+H.T)/2,s
def polish(p,y,n,run):
    for _ in range(40):
        f,g=fg(p,y,n,run); H,s=hess(p,y,n,run)
        try: d=np.linalg.solve(H,g*s)*s
        except Exception: return None
        if not np.all(np.isfinite(d)): return None
        t=1.
        while t>1e-4 and not fg(p-t*d,y,n,run)[0]<=f+1e-12*abs(f): t/=2
        p=p-t*d
        if np.max(np.abs(d/s))<1e-9: break
    f,g=fg(p,y,n,run); H,s=hess(p,y,n,run)
    if np.max(np.abs(g*s))>1e-6 or np.linalg.eigvalsh(H)[0]<1e-7 or abs(p[0])>25: return None
    return f,p
if __name__=="__main__":
    seed,secs,cens=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]=="run"; R=np.random.default_rng(seed); t0=time.time(); top=[]; sets=peaks=0
    while time.time()-t0<secs:
        N=int(R.choice([3,4,5,6,8,10,20,50,100],p=[.15,.15,.15,.15,.1,.1,.1,.05,.05])); y=np.sort([R.normal(size=N),np.log(R.weibull(2,N)),np.r_[R.normal(0,.3,N//2),R.normal(R.uniform(0,4),.3,N-N//2)]][R.integers(3)])
        for _ in range(R.integers(0,3)):
            i=R.integers(1,N); y[i]=y[i-1]+10**R.uniform(-4,-.5)
        y=np.unique(y); n=np.ones(len(y)); run=np.zeros(len(y),bool)
        if cens: run=R.random(len(y))<R.choice([.2,.5,.8]); run[R.integers(len(y))]=False; run[R.integers(len(y))]=False
        if (~run).sum()<2: continue
        sets+=1; gap=np.diff(y); dl=np.minimum(np.r_[np.inf,gap],np.r_[gap,np.inf])
        for _ in range(12):
            i=R.integers(len(y)); st=np.array([R.normal(-1,1.5),y[i]+R.normal()*.1*dl[i],np.log(R.uniform(1,6)/dl[i]),R.choice(y),R.uniform(-.5,2.5)])
            o=minimize(fg,st,args=(y,n,run),jac=True,method="BFGS",options=dict(maxiter=400)); q=o.x
            if not np.all(np.isfinite(q)) or np.exp(max(q[2],q[4]))*np.min(gap)>50: continue
            v=polish(q,y,n,run)
            if v is None: continue
            peaks+=1; p=v[1]
            for k in(0,1):
                b=np.exp(p[2+2*k]); z=b*(y-p[1+2*k]); j=int(np.argmin(np.abs(z))); top.append((b*np.min(gap),b*dl[j],N,round(z[j],3),(~run).sum()))
    top.sort(reverse=True); print(cens,"sets",sets,"peaks",peaks,"largest b d:",[tuple(np.round(v,3)) for v in top[:5]]); top.sort(key=lambda v:-v[1]); print("  largest b*gap at its age:",[tuple(np.round(v,3)) for v in top[:5]])

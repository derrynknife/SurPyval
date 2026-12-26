import sys,warnings,time,pickle;import numpy as np
from collections import Counter
from scipy import stats as st
from scipy.optimize import minimize
import surpyval as sp
from surpyval.degradation import DestructiveDegradation as D
seed,count=int(sys.argv[1]),int(sys.argv[2]);OUT=sys.argv[3] if len(sys.argv)>3 else None
r=np.random.default_rng(seed);C=Counter();res=[]
from scipy.special import log_ndtr
class N:
    logpdf=staticmethod(lambda z:-.5*z*z-.9189385332046727);logcdf=staticmethod(log_ndtr);logsf=staticmethod(lambda z:log_ndtr(-z))
class L:
    logpdf=staticmethod(lambda z:-np.logaddexp(0,z)-np.logaddexp(0,-z));logcdf=staticmethod(lambda z:-np.logaddexp(0,-z));logsf=staticmethod(lambda z:-np.logaddexp(0,z))
class S:
    logpdf=staticmethod(lambda z:z-np.exp(z));logsf=staticmethod(lambda z:-np.exp(z));logcdf=staticmethod(lambda z:np.log(-np.expm1(-np.exp(z))))
class G:
    logpdf=staticmethod(lambda z:-z-np.exp(-z));logcdf=staticmethod(lambda z:-np.exp(-z));logsf=staticmethod(lambda z:np.log(-np.expm1(-np.exp(-z))))
LAW=dict(Normal=(N,0,0),LogNormal=(N,1,0),Logistic=(L,0,0),Gumbel=(S,0,0),GumbelLEV=(G,0,0),Weibull=(S,1,1),LogLogistic=(L,1,1))
PHI=dict(linear=lambda t:t,sqrt=np.sqrt,log=np.log,reciprocal=lambda t:1/t)
def ll(v,law,phi,y,c):
    d,lg,al=LAW[law]
    with np.errstate(all="ignore"):
        m=v[0]+v[1]*phi
        if al:
            if m.min()<=0: return -np.inf
            m=np.log(m);s=np.exp(-v[2])
        else: s=np.exp(v[2])
        w=np.log(y) if lg else y;z=(w-m)/s
        t=np.where(c==0,d.logpdf(z)-np.log(s)-(w if lg else 0),np.where(c==1,d.logsf(z),d.logcdf(z))).sum()
    return t if np.isfinite(t) else -np.inf
def search(law,phi,y,c,extra,r):
    d,lg,al=LAW[law];a=phi.mean();b=np.ptp(phi) or 1;w=np.log(y) if lg and not al else y;o,sc=(w.mean(),w.std()+1e-3*abs(w.mean())+1e-9)
    def un(u): # u: level at min phi, level at max phi, log scale; scaled
        if al: p0,p1=np.exp(u[0])*o,np.exp(u[1])*o
        else: p0,p1=o+sc*u[0],o+sc*u[1]
        B=(p1-p0)/b;ls=u[2] if al else u[2]+np.log(sc)
        return np.array([p0-B*phi.min(),B,ls])
    def f(u):
        with np.errstate(all="ignore"): q=ll(un(u),law,phi,y,c)
        return -q if np.isfinite(q) else 1e300
    best=(1e300,None)
    for k in range(4):
        x=r.normal(size=3)*[1,1,1.] + ([0,0,1.] if al else [0,0,-.5])
        for _ in range(2):
            R=minimize(f,x,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=700));x=R.x
        if R.fun<best[0]: best=(R.fun,R.x)
    return -best[0],best[1],un(best[1]) if best[1] is not None else None,f
for k in range(count):
    law=list(LAW)[k%7];tr=list(PHI)[int(r.integers(0,4))];nt=int(r.integers(1,5));n=int(r.integers(3,10));T=np.round(r.uniform(1,20,nt),1);t=r.choice(T,n)
    lin=r.random()<.12
    y=20+r.uniform(-.8,1)*PHI[tr](t)
    if not lin: y=y*np.exp(.2*r.normal(size=n))
    y=np.round(y,int(r.integers(0,3)));y=np.maximum(y,.5)
    pc=r.choice([0,.3,.7,1.],p=[.4,.3,.2,.1]);c=np.where(r.random(n)<pc,r.choice([-1,1],n),0)
    t=np.asarray(t,float);phi=PHI[tr](t);b,u,v,f=(-np.inf,None,None,None) if OUT else search(law,phi,y,c,None,np.random.default_rng(k))
    t0=time.time();p=None;gap=None
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            m=D.fit(t,y,threshold=5.,c=c,distribution=getattr(sp,law),transform=tr);tag=m.maximum;gap=getattr(m,"maximum_gap",None)
            scale=np.log(m.sigma);p=ll([*m.beta,scale],law,phi,y,c);
        except Exception as e: tag=type(e).__name__+": "+str(e)[:60 if not isinstance(e,sp.utils.no_maximum.NoFiniteMaximumError) else 160]
    warn=[str(x.message)[:50] for x in W if "Runtime" not in x.category.__name__]
    C[law if tag=="verified" else "",tag[:28]]+=1;res.append((k,law,tr,tag,p,m.beta.tolist()+[m.sigma] if p is not None else None,warn))
    inter=False
    if u is not None:
        h=1e-3;H=np.array([[ (f(u+h*(np.eye(3)[i]+np.eye(3)[j]))-f(u+h*(np.eye(3)[i]-np.eye(3)[j]))-f(u-h*(np.eye(3)[i]-np.eye(3)[j]))+f(u-h*(np.eye(3)[i]+np.eye(3)[j])))/(4*h*h) for j in range(3)] for i in range(3)])
        inter=np.all(np.isfinite(H)) and np.linalg.eigvalsh(H)[0]>1e-3 and np.max(np.abs(u))<8
    if p is not None and b-p>(gap if gap is not None else 1e-6)+1e-8 : print("SHORT" if tag!="verified" else "FALSE VERIFIED",seed,k,law,tr,tag,b-p,"inter",inter,"warn",warn)
    if tag.startswith("NoFinite") and inter: print("GOOD REFUSED?",seed,k,law,tr,tag,b,v,list(t),list(y),list(c))
    if tag=="verified" and not inter: C["verified, my peak not clean"]+=1
print({str(a):b for a,b in sorted(C.items(),key=str)})
if OUT: pickle.dump(res,open(OUT,"wb"))

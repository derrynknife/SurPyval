"""Independent likelihoods and samples for reading the growth proofs. Seeds fixed first."""
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
warnings.simplefilter("ignore")

# e = 1 + psi throughout, so that psi next to -1 keeps its digits
def den(t,b,e): return -np.expm1(-b*t)+e*np.exp(-b*t)
def rise(l,r,b,e):
    l,r=np.asarray(l,float),np.asarray(r,float)
    return e*np.exp(-b*l)*(-np.expm1(-b*(r-l)))/(den(l,b,e)*den(r,b,e))
def log_rate(t,b,e):
    t=np.asarray(t,float); return np.log(b)+np.log(e)-b*t-2*np.log(den(t,b,e))

class Sample:
    """systems: list of dict(start,end,x,counts=[(l,r,n)])"""
    def __init__(s,systems): s.sys=systems; s.N=sum(len(q["x"])+sum(n for *_,n in q.get("counts",[])) for q in systems)
    def profile(s,b,e):
        out=0.;total=0.
        for q in s.sys:
            if len(q["x"]): out+=np.sum(log_rate(q["x"],b,e))
            for l,r,n in q.get("counts",[]):
                if n: out+=n*np.log(rise(l,r,b,e))-gammaln(n+1)
            total+=rise(q["start"],q["end"],b,e)
        return out+s.N*np.log(s.N/total)-s.N, s.N/total
    def ll(s,p):
        a,b,psi=p; v,ah=s.profile(b,1+psi); r=a/ah
        return v-s.N*(r-1-np.log(r))
    def args(s):
        x,i,c,n,tl=[],[],[],[],[]
        for k,q in enumerate(s.sys):
            if q.get("counts"):
                for l,r,m in q["counts"]:
                    x.append([l,r]);i.append(k);c.append(2);n.append(m);tl.append(q["start"])
            else:
                for v in q["x"]: x.append(v);i.append(k);c.append(0);n.append(1);tl.append(q["start"])
                if not len(q["x"]) or q["end"]>q["x"][-1]: x.append(q["end"]);i.append(k);c.append(1);n.append(1);tl.append(q["start"])
        return dict(x=x,i=i,c=c,n=n,tl=tl)

def search(s,starts,last):
    """highest profile over (log b, psi in (-1,inf)) from many starts"""
    f=lambda u:-_v(s,u)
    best=(-np.inf,None)
    for u in starts:
        r=minimize(f,u,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=3000))
        if -r.fun>best[0]: best=(-r.fun,r.x)
    return best
def _v(s,u):
    b=np.exp(np.clip(u[0],-25,25)); e=np.exp(np.clip(u[1],-60,300))
    with np.errstate(all="ignore"): v=s.profile(b,e)[0]
    return v if np.isfinite(v) else -1e300

def draw(rng,kind):
    T=float(rng.choice([1,40,1000.]))
    shape=rng.choice(["peak","fall","flat","rise"])
    def times(n,lo,hi):
        u=rng.random(n)
        if shape=="peak": v=np.clip(rng.normal(.5,.2,n),0.001,.999)
        elif shape=="fall": v=np.minimum(rng.exponential(.3,n),.999)
        elif shape=="flat": v=u
        else: v=u**.4
        return np.unique(np.round(lo+(hi-lo)*np.sort(v),6))
    m=1 if kind in("one","late","counts") else int(rng.integers(2,4))
    out=[]
    for k in range(m):
        end=T*(1 if k==0 else rng.uniform(.4,1))
        start=0. if kind in("one","many","counts") else round(float(rng.uniform(0,.4)*end),3)
        n=int(rng.integers(2,14))
        if kind=="counts":
            e=np.linspace(0,T,int(rng.integers(3,8))+1); x=times(n+3,0,T)
            c=np.histogram(x,e)[0]
            if rng.random()<.3: c[0]=0
            out.append(dict(start=0.,end=T,x=[],counts=[(e[j],e[j+1],int(c[j])) for j in range(len(c))]))
        else:
            x=times(n,start,end); x=x[(x>start)&(x<=end)]
            if rng.random()<.4 and len(x): end=float(x[-1])
            out.append(dict(start=start,end=end,x=x))
    return Sample(out)

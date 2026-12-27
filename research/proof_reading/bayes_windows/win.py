"""The log chance of a window of one cause beside others: the Bayesian rule against an integral of my own, in logs, in pieces cut where each law's hazard rises."""
import sys,json,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore"); from scipy.special import log_ndtr,ndtri_exp,logsumexp
from surpyval.univariate.competing_risks.parametric._joint_bayes import window_log_probability as W
X,Wt=np.polynomial.legendre.leggauss(16); lev=np.r_[np.geomspace(1e-18,800,420)]
class Law:
    def __init__(s,k,p): s.k,s.p=k,p
    def H(s,t):
        a,b=s.p
        with np.errstate(all="ignore"):
            L=np.log(t)
            if s.k=="LogNormal": return -log_ndtr(-(L-a)/b)
            if s.k=="Normal": return -log_ndtr(-(t-a)/b)
            if s.k=="Gumbel": return np.exp(np.minimum((t-a)/b,700))
            z=b*(L-np.log(a)); return np.exp(np.minimum(z,700)) if s.k=="Weibull" else np.logaddexp(0,z)
    def lf(s,t):
        a,b=s.p
        with np.errstate(all="ignore"):
            L=np.log(t)
            if s.k in("LogNormal","Normal"): z=((L if s.k=="LogNormal" else t)-a)/b; return -z*z/2-.5*np.log(2*np.pi)-np.log(b)-(L if s.k=="LogNormal" else 0)
            if s.k=="Gumbel": z=(t-a)/b; return z-np.exp(np.minimum(z,700))-np.log(b)
            z=b*(L-np.log(a)); return np.log(b)-L+z-(np.exp(np.minimum(z,700)) if s.k=="Weibull" else 2*np.logaddexp(0,z))
    def inv(s,h):
        a,b=s.p
        with np.errstate(all="ignore"):
            if s.k=="LogNormal": return np.exp(a-b*ndtri_exp(-h))
            if s.k=="Normal": return a-b*ndtri_exp(-h)
            if s.k=="Gumbel": return a+b*np.log(h)
            return a*np.exp((np.log(h) if s.k=="Weibull" else np.log(np.expm1(h)))/b)
def truth(i,a,b,L):
    real=any(l.k in("Normal","Gumbel") for l in L)
    lo=a if np.isfinite(a) else (min(l.p[0]-l.p[1]*(40 if l.k=="Normal" else 700) for l in L if l.k in("Normal","Gumbel")) if L[i].k in("Normal","Gumbel") else 0.)
    base=lo; w=b-base; cut=[base+w*np.geomspace(1e-300 if base==0 else 1e-16,1,900),base+w*np.linspace(0,1,120)]
    for l in L:
        h0=float(l.H(max(lo,1e-300) if not l.k in("Normal","Gumbel") else lo))
        for h in (lev,h0+lev,float(l.H(b))-lev): u=l.inv(h[h>0]); cut.append(u[np.isfinite(u)])
    if L[i].k in("Normal","LogNormal"): z=np.linspace(-38,38,400); u=L[i].p[0]+L[i].p[1]*z; cut.append(np.exp(np.minimum(u,700)) if L[i].k=="LogNormal" else u)
    u=np.unique(np.concatenate(cut)); u=u[(u>=lo)&(u<=b)&((u>0) if L[i].k not in("Normal","Gumbel") else True)]
    if np.isfinite(a): u=np.unique(np.r_[a,u])
    if len(u)<2: return -np.inf
    h=np.diff(u)[:,None]/2; x=u[:-1,None]+h*(1+X); v=L[i].lf(x)+np.log(h)+np.log(Wt)
    for j,l in enumerate(L):
        if j!=i: q=l.H(x); v=v-np.where(np.isnan(q),0,q)
    return float(logsumexp(np.where(np.isfinite(v),v,-np.inf)))
if __name__=="__main__":
    r=np.random.default_rng(int(sys.argv[1])); out=[]
    for q in range(int(sys.argv[2])):
        m=int(r.choice([2,2,2,3])); L=[]
        for _ in range(m):
            k=str(r.choice(["Weibull","LogNormal","LogLogistic","Weibull","Normal","Gumbel"])); c=10**r.uniform(-.5,1.3); s=10**r.uniform(-.7,1.7); L.append(Law(k,[c,s] if k in("Weibull","LogLogistic") else [np.log(c),1.3/s] if k=="LogNormal" else [c,c/s]))
        lo=10**r.uniform(-.7,1.4); b=lo*(1+10**r.uniform(-3,1)); a=-np.inf if r.random()<.5 else lo; T=truth(0,a,b,L)
        if not T>-600: continue
        G=float(W(0,np.array([a]),np.array([b]),[getattr(sp,l.k) for l in L],[-np.inf if l.k in("Normal","Gumbel") else 0. for l in L],[[np.array([[v]]) for v in l.p] for l in L])[0,0]); out.append([[l.k for l in L],[list(map(float,l.p)) for l in L],a,b,T,G])
    json.dump(out,open(sys.argv[3],"w"))

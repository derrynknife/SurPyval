"""The chance of a window from 0 by one of two causes, against 50 digits, on the tree on the path."""
import sys; sys.path.append(sys.argv[1])
import mpmath as mp,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore"); mp.mp.dps=50
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
# hazards as functions of L = log age
def logF_H(name,p):
    a,b=map(mp.mpf,p)
    if name=="Weibull": H=lambda L:mp.exp(b*(L-mp.log(a))); return H,lambda L:mp.log(b)+b*(L-mp.log(a))   # H, log(dH/dL)
    if name=="LogLogistic": H=lambda L:mp.log1p(mp.exp(b*(L-mp.log(a)))); return H,lambda L:mp.log(b)-mp.log1p(mp.exp(-b*(L-mp.log(a))))
    if name=="LogNormal":
        S=lambda L:mp.erfc((L-a)/b/mp.sqrt(2))/2; return (lambda L:-mp.log(S(L))),lambda L:-((L-a)/b)**2/2-mp.log(b*mp.sqrt(2*mp.pi))-mp.log(S(L))
    if name=="Gamma":
        Q=lambda L:mp.gammainc(a,b*mp.exp(L),mp.inf,regularized=True) if L>-600 else 1-mp.exp(a*(L+mp.log(b)))/mp.gamma(a+1)
        return (lambda L:-mp.log(Q(L))),lambda L:a*(L+mp.log(b))-b*mp.exp(L)-mp.loggamma(a)-mp.log(Q(L))
def exact(i,spec,x):
    A=[logF_H(*s) for s in spec]; j=1-i; f=lambda L:mp.exp(A[i][1](L)-A[i][0](L)-A[j][0](L)); X=mp.log(x)
    w=1/(mp.mpf(spec[i][1][1]) if spec[i][0] in("Weibull","LogLogistic") else 1/mp.mpf(spec[i][1][1]) if spec[i][0]=="LogNormal" else mp.mpf(spec[i][1][0]))
    pts=[X-w*k for k in (130,80,50,30,20,12,7,4,2,1,mp.mpf("0.5"),mp.mpf("0.1"),0)]; 
    if spec[i][0]=="LogNormal": pts=sorted(set([X-w*k for k in(40,20,12,8,6,5,4,3,2,1.5,1,.5,.25,.1,0)]))
    ws=1/mp.mpf(spec[j][1][1]) if spec[j][0] in("Weibull","LogLogistic") else None
    if ws and ws<w: pts=sorted(set(pts+[X-ws*k for k in (20,8,4,2,1) if ws*k<w*100]))
    return mp.quad(f,pts)
def got(i,spec,x):
    d=J.prepare(["a","b"],[getattr(sp,s[0]) for s in spec],np.array([[0.,x]]*2),np.array([2,2]),np.ones(2),np.array(["a","b"],dtype=object),np.array([[-np.inf,np.inf]]*2)); th=np.concatenate([s[1] for s in spec]).astype(float); d.adapt(th); return float(J.window_probability(i,d.rows[i],d,J.split(th,d.sizes))[0]),bool(getattr(d.rows[i],"early",np.zeros(0)).size)
r=np.random.default_rng(20461250); worst={}
for k in range(int(sys.argv[2])):
    names=["Weibull","Weibull"] if k%3==0 else [["Weibull","LogLogistic","LogNormal","Gamma"][int(v)] for v in r.integers(0,4,2)]
    def par(n):
        s=10**r.uniform(-3.3,-.3)
        return [float(10**r.uniform(-1,2)),s] if n in("Weibull","LogLogistic") else [float(r.normal(1,2)),1/s] if n=="LogNormal" else [s,float(10**r.uniform(-2,1))]
    spec=[(n,par(n)) for n in names]; x=float(10**r.uniform(-1,1.3))
    e=exact(0,spec,x); g,early=got(0,spec,x); err=abs(g/float(e)-1); key=("-".join(names),"early" if early else "from 0"); old=worst.get(key,(0,0)); worst[key]=(old[0]+1,max(old[1],err))
    if err>1e-8: print(f"{err:.1e}",early,spec,x,float(e),g)
[print(k,v[0],f"{v[1]:.1e}") for k,v in sorted(worst.items())]

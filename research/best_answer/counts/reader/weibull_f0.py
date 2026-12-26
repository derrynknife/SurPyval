"""PromotionTime(Weibull): is there a best member? By my own profile over the
shape b, in k and q >= 0 at each (concave), the integrals by the incomplete
gamma of mpmath-free closed forms, late entry too. At b* = argmax P(b) a
member is best iff s(b*) > 0 (Theorem 23 a, c; with late entry the same at
each b). Data are moved across the edge: python weibull_f0.py FIRST LAST"""
import sys,warnings,numpy as np,surpyval as sp
from scipy.optimize import brentq,minimize_scalar
from collections import Counter
np.seterr(all="ignore"); C=Counter()
def profile(b,x,f,e):
    """P(b), q, s(b) scaled; log-lik = R log b + sum (b-1) y + sum_f(k - q w) - e^k sum J(q), J=(exp(-q we)-exp(-q w))/q"""
    w,we=x**b,e**b; R=f.sum(); W=np.sum(w-we); sf=w[f].sum()
    # k out: e^k = R/sum J.  phi(q) = -R log sum J(q) - q sf
    def J(q): return W if q==0 else np.sum(np.exp(-q*we)*-np.expm1(-q*(w-we)))/q
    s=R*np.sum(w**2-we**2)/2/W-sf           # slope at q=0
    def dphi(q):
        A=np.sum(np.exp(-q*we)-np.exp(-q*w)); B=np.sum(w*np.exp(-q*w)-we*np.exp(-q*we)); return -R*(B/A-1/q)-sf
    q=0.
    if s>0:
        hi=1/w.mean()
        while dphi(hi)>0: hi*=2
        lo=hi
        while dphi(lo)<=0 and lo>1e-13: lo/=2
        q=brentq(dphi,lo,hi,xtol=1e-300,rtol=1e-13) if dphi(lo)>0 else 0.
    base=R*np.log(b)+(b-1)*np.log(x[f]).sum()+R*np.log(R)-R
    return base-R*np.log(J(q))-q*sf,q,s/sf
def truth(x,f,e):
    u=x.max(); x,e=x/u,e/u; g=np.exp(np.linspace(-4,5,901)); P=np.array([profile(b,x,f,e)[0] for b in g]); best=[]
    for i in np.flatnonzero((P>=np.r_[-np.inf,P[:-1]])&(P>=np.r_[P[1:],-np.inf])):
        a=(g[max(i-1,0)],g[min(i+1,900)]); m=minimize_scalar(lambda b:-profile(b,x,f,e)[0],bounds=a,method="bounded",options=dict(xatol=1e-12)); best.append((-m.fun,m.x))
    top,b=max(best); return top-f.sum()*np.log(u),b,profile(b,x,f,e)[2],len(best)
def said(x,f,e,late):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: m=sp.PromotionTime(sp.Weibull).fit(x,c=1-f.astype(int),**(dict(tl=e) if late else {})); return m.maximum,-float(m.neg_ll())
        except Exception as z: return type(z).__name__,str(z)[:90]
def judge(tag,x,f,e,late):
    top,b,s,peaks=truth(x,f,e); w,v=said(x,f,e,late); has=s>0
    C[(tag,"late" if late else "new",w,"a best member" if has else "none")]+=1; C["peaks %d"%peaks]+=1
    if w=="NoFiniteMaximumError" and has and s>1e-12: print("REFUSED WRONGLY",tag,late,s,b,x.tolist(),f.tolist(),e.tolist())
    if w=="verified" and not has: print("VERIFIED WRONGLY",tag,late,s,b,v,top)
    if w!="NoFiniteMaximumError" and isinstance(v,float) and v>top+1e-7: print("MY SEARCH SHORT",tag,v,top)
    if w=="verified" and v<top-2e-6: print("BELOW",tag,late,v,top)
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    rng=np.random.default_rng([seed,61]); N=int(rng.choice([6,15,40])); x=np.round(rng.weibull(1.6,N)*10+.05,2); f=rng.random(N)<.7
    if np.unique(x[f]).size<2: continue
    for late in (False,True):
        e=np.where(rng.random(N)<.5,np.round(x*rng.uniform(.1,.6,N),2),0.) if late else np.zeros(N)
        judge("as drawn",x,f,e,late)
        # add units still running at T: far out there is a best member, near none
        r=max(1,N//5); mk=lambda T:(np.r_[x,np.full(r,T)],np.r_[f,np.zeros(r,bool)],np.r_[e,np.zeros(r)])
        S=lambda T: truth(*mk(T))[2]; a,b=x.max()*.3,x.max()*3
        if not(S(a)<0<S(b)): C["no edge between"]+=1; continue
        for _ in range(45):
            m=(a+b)/2
            if S(m)>0: b=m
            else: a=m
        for d in (3e-2,1e-3,1e-5,1e-8,1e-11):
            judge("above edge %.0e"%d,*mk(b*(1+d)),late); judge("below edge %.0e"%d,*mk(a*(1-d)),late)
for k,v in sorted(C.items(),key=str): print(k,v)

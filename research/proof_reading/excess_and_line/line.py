"""AcceleratedLife with a life that is a line in one stress, against a profile over the line written apart."""
import sys,warnings,pickle,time;import numpy as np;from collections import Counter
from scipy.special import log_ndtr
import surpyval as sp;from surpyval import life_models as lm
seed,count=int(sys.argv[1]),int(sys.argv[2]);OUT=sys.argv[3] if len(sys.argv)>3 else None
def parts(law,z):
    if law in("Weibull","Exponential"):
        e=np.exp(np.minimum(z,700));return (z-e,1-e,-e),(-e,-e,-e),None
def terms(law,z,c):
    with np.errstate(all="ignore"):
        if law in("Weibull","Exponential"):
            e=np.exp(np.minimum(z,600));q=np.expm1(-e);F=np.log(-q);f=e*np.exp(-e)/-q
            return np.where(c==0,z-e,np.where(c==1,-e,F)),np.where(c==0,1-e,np.where(c==1,-e,f))
        if law=="LogLogistic":
            P=1/(1+np.exp(-z));return np.where(c==0,-np.logaddexp(0,z)-np.logaddexp(0,-z),np.where(c==1,-np.logaddexp(0,z),-np.logaddexp(0,-z))),np.where(c==0,1-2*P,np.where(c==1,-P,1-P))
        g=-.5*z*z-.9189385332046727;S,F=log_ndtr(-z),log_ndtr(z);return np.where(c==0,g,np.where(c==1,S,F)),np.where(c==0,-z,np.where(c==1,-np.exp(g-S),np.exp(g-F)))
from scipy.optimize import minimize
def P(law,o,y,c,n,w,x0=None):
    """highest over (log b, a) with life c*((1-t)(1-w)+t w), o the log-odds of t"""
    r=np.logaddexp(np.log1p(-w,where=w<1,out=np.full(w.size,-np.inf))-np.logaddexp(0,o),np.log(w,where=w>0,out=np.full(w.size,-np.inf))-np.logaddexp(0,-o))
    v=y-r;R=n[c==0].sum()
    def f(u):
        b=np.exp(u[0]) if law!="Exponential" else 1.;z=b*v-u[1];l,s=terms(law,z,c)
        val=n@l+R*np.log(b);
        if not np.isfinite(val): return 1e300,np.zeros(2)
        return -val,-np.array([(n*s)@v*b+R if law!="Exponential" else 0.,-(n@s)])
    best=None
    m=v@n/n.sum();sd=np.sqrt((v-m)**2@n/n.sum())+1e-9
    for st in ([-np.log(sd),m/sd] if law!="Exponential" else [0,m],)+((x0,) if x0 is not None else ()):
        q=minimize(f,st,jac=True,method="BFGS",options=dict(gtol=1e-9,maxiter=300))
        if best is None or q.fun<best[0]: best=(q.fun,q.x)
    return -best[0],best[1]
r=np.random.default_rng(seed);C=Counter();res=[]
for i in range(count):
    law=["Weibull","Exponential","LogNormal"][i%3];ns=int(r.integers(2,6));st=np.sort(r.choice(np.round(np.r_[r.uniform(1,9,6),[1,2,4,8]],1),ns,replace=False));m=int(r.integers(ns+1,16))
    if np.unique(st).size<2: continue
    Z=np.r_[st,r.choice(st,m-ns)];sc=r.choice(["line","wild","far"]);u=r.random(8)
    life=np.maximum(r.uniform(1,20)+r.uniform(-3,3)*Z,.3) if sc!="wild" else 10.0**r.uniform(-2,2,m)
    x=np.round(life*r.weibull(r.choice([.8,2,5]),m)+.001,4)*(10.0**r.uniform(-6,6) if sc=="far" else 1);c=np.where(r.random(m)<r.choice([0,.3,.6]),r.choice([1,1,-1],m),0);n=r.integers(1,5,m) if r.random()<.4 else np.ones(m,int);wt=np.round(r.uniform(.2,3,m),2) if r.random()<.25 else None
    if not (c==0).any(): continue
    F=sp.AcceleratedLife(getattr(sp,law),lm.Linear);t0=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:M=F.fit(x,Z,c=c,n=n,**({"w":wt} if wt is not None else {}));tag=M.maximum
        except Exception as e:M=None;tag=type(e).__name__+" "+str(e)[:60]
    dt=time.time()-t0;C[law,tag]+=1;res.append((i,law,sc,tag,None if M is None else float(M.neg_ll()),None if M is None else np.asarray(M.params).tolist(),len(W),dt))
    if OUT or M is None: continue
    N=n*(wt if wt is not None else 1.);y=np.log(x);yy=y-y.mean();w=(Z-Z.min())/np.ptp(Z);G=np.linspace(-30,30,91);v=[];x0=None
    for o in G: a,x0=P(law,o,yy,c,N,w,x0);v.append(a)
    v=np.array(v);k=int(np.argmax(v));lo,hi=G[max(k-1,0)],G[min(k+1,90)];x0=None
    for _ in range(4):
        g=np.linspace(lo,hi,13);q=[P(law,o,yy,c,N,w) for o in g];h=int(np.argmax([a[0] for a in q]));lo,hi=g[max(h-1,0)],g[min(h+1,12)]
    best=max(v[k],q[h][0]);const=-float(N[c==0]@y[c==0]);best+=const+0.0
    ll=-float(M.neg_ll());short=best-ll;far=max(v[0],v[-1])+const;gap=getattr(M,"maximum_gap",None)
    if tag=="verified" and short>gap*1.0001+1e-7*(1+abs(best)/50): print("FALSE VERIFIED",seed,i,law,sc,short,gap,M.params,"weights" if wt is not None else "")
    if tag=="verified" and best<=far+1e-9: print("VERIFIED AT AN END",seed,i,law,best-far)
    if tag!="verified" and short>1e-4: C["short",tag,"warned" if W else "silent"]+=1
    from surpyval.univariate.regression.accelerated_life import _linear_life as L
    fo=L.line_of(sp.__dict__[law],lm.Linear,M.data,False)
    if fo:
        E=L.maximum_exists(M)
        if E and E[0] and best<=far+1e-9: print("EXISTS WRONG",seed,i,law,best-far)
        s=N.sum()/len(N) if False else (wt@n/n.sum() if wt is not None else 1.)
        for j,d in enumerate((2e-6,1e-4,1e-2,1.)):
            o=L.look(fo[0],best/s-d);C["moved","proven" if o.gap is not None else "better" if o.better else "none"]+=1
            if o.gap is not None and d>1.1e-6 and abs(best)<1e4: print("MOVED PROVEN",seed,i,law,d,o.gap,"weights" if wt is not None else "")
print({str(a):b for a,b in sorted(C.items(),key=str)})
if OUT: pickle.dump(res,open(OUT,"wb"))

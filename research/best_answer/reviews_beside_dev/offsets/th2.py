"""Exponential and Rayleigh with an offset: the fits that name Theorem 2, beside the best in 40 digits (concave in (b, m), z = b x - m)."""
import numpy as np,surpyval as sp,warnings,collections,mpmath as mp,sys; warnings.simplefilter("ignore"); mp.mp.dps=40; print(sp.__file__)
C=collections.Counter(); r=np.random.default_rng([271226,22]); worst=0
def best(nm,x,c,n):
    X=[mp.mpf(float(v)) for v in x]; w=[mp.mpf(float(v)) for v in n]; f=[k==0 for k in c]; x1=min(v for v,q in zip(X,f) if q); R=sum(a for a,q in zip(w,f) if q)
    if nm=="Exponential":
        T=sum(a*max(v-x1,0) for a,v in zip(w,X)); return R*mp.log(R/T)-R,x1
    # profile in the offset: b^2 = 2R / S(g) with S = sum n (x-g)+^2 ; the log-likelihood is quasi concave along it -> golden section on g below x1
    def L(g):
        S=sum(a*max(v-g,0)**2 for a,v in zip(w,X)); s=sum(a*mp.log(v-g) for a,v,q in zip(w,X,f) if q); return R*mp.log(2*R/S)+s-R
    sp_=max(X)-min(X); lo,hi=mp.mpf(0),mp.mpf(1)
    # g = x1 - span*t/(1-t)
    G=lambda t:x1-sp_*t/(1-t); h=[mp.mpf(10)**mp.mpf(-20+i*mp.mpf(20)/400) for i in range(400)]; v=[L(G(t)) for t in h]; k=max(range(400),key=lambda i:v[i]); a,b=h[max(k-1,0)],h[min(k+1,399)]; q=(mp.sqrt(5)-1)/2
    for _ in range(90):
        u,z=b-q*(b-a),a+q*(b-a)
        if L(G(u))>L(G(z)): b=z
        else: a=u
    return max(L(G((a+b)/2)),v[k]),G((a+b)/2)
def at(nm,x,c,n,p,g):
    p=mp.mpf(float(p)); g=mp.mpf(float(g)); t=mp.mpf(0)
    for v,k,a in zip(x,c,n):
        z=mp.mpf(float(v))-g; a=mp.mpf(float(a))
        if nm=="Exponential": t+=a*((mp.log(p) if k==0 else 0)-p*max(z,0))
        else: t+=a*((mp.log(z)-2*mp.log(p) if k==0 else 0)-max(z,0)**2/2/p**2)
        if k==0 and z<0: return -mp.inf
    return t
for i in range(int(sys.argv[1])):
    nm=("Exponential","Rayleigh")[i%2]; m=int(r.choice([2,3,5,12,40,300])); x=(r.weibull(r.choice([.7,2,8]),m)*10+r.choice([0,20,1000]))*10.**r.choice([0,0,-20,20,-100,100])
    if r.uniform()<.4: s=10.**np.floor(np.log10(x.max())); x=np.round(x/s,1)*s+s/10
    c=np.where(r.uniform(size=m)<r.choice([0,.4,.9]),1,0); c[int(r.integers(m))]=0; n=r.integers(1,2000,m) if r.uniform()<.3 else np.ones(m,int); w=r.uniform(.01,5,m) if r.uniform()<.25 else None
    if r.uniform()<.3: j=int(r.integers(m)); c[j]=1 if (c==0).sum()>1 or c[j]==1 else 0; x[j]=x.min()*.5 if c[j]==1 else x[j]   # a unit running from before the first failure
    kw={} if w is None else dict(w=w)
    try: M=getattr(sp,nm).fit(x,c=c,n=n,offset=True,**kw)
    except Exception as e: C[nm,type(e).__name__,str(e)[:70]]+=1; f=x[c==0]; C[nm,type(e).__name__,"unit beyond x1",bool((x>f.min()).any())]+=1; continue
    k=M.maximum_check()
    if M.maximum!="verified" and C["shown"]<12: C["shown"]+=1; print(i,nm,M.maximum,k.gap,"m",m,"x",float(x.min()),float(x.max()),"run before",bool((x[c==1]<x[c==0].min()).any()),"n",n.max(),"w",w is not None,M.params,M.gamma,k.why[:150])
    C[nm,M.maximum,k.status,k.theorem]+=1
    N=n if w is None else n*w; b,g=best(nm,x,c,N); d=float(b-at(nm,x,c,N,M.params[0],M.gamma))
    if k.status=="proven":
        s=1. if w is None else n.sum()/ (n*w).sum(); lim=max(k.gap,1e-6); worst=max(worst,d)
        if d>1.1*lim: print("BAD",i,nm,m,d,k.gap,M.params,M.gamma,float(g),"x",x.min(),x.max(),"weights",w is not None,"units",n.sum())
    elif d>1e-5: C[nm,"not proven and short"]+=1
    if C["one"]<1: C["one"]+=1; print(sp.from_dict(M.to_dict()).maximum_check())
    q=sp.from_dict(M.to_dict()); C["saved same",q.maximum==M.maximum,q.maximum_check().status==k.status,q.maximum_check().theorem==k.theorem]+=1
[print(*a) for a in sorted(C.items(),key=str)]; print("furthest below",worst)

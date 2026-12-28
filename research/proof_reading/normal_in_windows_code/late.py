"""Failures and running units with late entries: the direct Normal against many
digits and against the search. PART SECONDS OUT; seeds 20261228, 2496, PART."""
import sys,time,warnings,json,collections
# (mpmath is needed)
import numpy as np, mpmath as mp, surpyval as sp
import surpyval.univariate.parametric.fitters.mle
M_=sys.modules["surpyval.univariate.parametric.fitters.mle"]
part,secs,out=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; rng=np.random.default_rng([20261228,2496,part])
def lS(z): return mp.log(mp.erfc(z/mp.sqrt(2))/2)
def haz(z): return mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)/(mp.erfc(z/mp.sqrt(2))/2)
def look(b,a,rows):           # minus the log-likelihood, in b=1/sigma, a=mu/sigma
    v=mp.mpf(0); g=[mp.mpf(0)]*2; H=[mp.mpf(0)]*3
    for y,s,c,n in rows:
        def add(sg,z,Y,d1,d2):
            g[0]+=sg*d1*Y; g[1]-=sg*d1; H[0]+=sg*d2*Y*Y; H[1]-=sg*d2*Y; H[2]+=sg*d2
        z=b*y-a
        if c==0: v+=n*(z*z/2-mp.log(b)+mp.log(2*mp.pi)/2); add(n,z,y,z,mp.mpf(1)); g[0]-=n/b; H[0]+=n/b**2
        else: h=haz(z); v-=n*lS(z); add(n,z,y,h,h*(h-z))
        if s is not None:
            z=b*s-a
            if z>-200: h=haz(z); v+=n*lS(z); add(-n,z,s,h,h*(h-z))
    return v,mp.matrix(g),mp.matrix([[H[0],H[1]],[H[1],H[2]]])
def best(b,a,rows):
    for _ in range(40):
        v,g,H=look(b,a,rows); d=mp.lu_solve(H,-g); l2=-(g.T*d)[0]; r=mp.mpf(1)
        while b+r*d[0]<=0: r/=2
        b,a=b+r*d[0],a+r*d[1]
        if abs(l2)<mp.mpf(10)**-40: return b,a,look(b,a,rows)
def data():
    m=int(rng.choice([2,3,5,8,20,60,300])); kind=str(rng.choice(["plain","all late","one failure","tail","early start","at entry","whole ages","near start","much running","one entry"]))
    loc=float(rng.choice([0,5,-3,1e3])); x=loc+2*rng.normal(size=m); c=(rng.random(m)<rng.choice([.2,.5,.8]))*1
    tl=np.where(rng.random(m)<.5,x-rng.exponential(1.5,m),-np.inf)
    if kind=="all late": tl=x-rng.exponential(1.5,m)
    if kind=="one failure": c[:]=1; c[0]=0
    if kind=="tail": a=float(rng.choice([4,12,40])); x=loc+a+rng.exponential(1/a,m); tl=np.where(rng.random(m)<.9,loc+a,-np.inf)
    if kind=="early start": tl=np.where(rng.random(m)<.5,-10.**rng.uniform(2,300,m),tl)
    if kind=="at entry": tl=np.where((c==1)&(rng.random(m)<.5),x,tl)
    if kind=="whole ages": x=np.round(x); tl=np.where(np.isfinite(tl),x-rng.integers(1,4,m),tl)
    if kind=="near start": tl=np.where(rng.random(m)<.5,x-10.**rng.uniform(-9,-1,m),tl)
    if kind=="much running": c=(np.arange(m)>0)*(rng.random(m)<.95)*1; x=np.where(c==1,loc-rng.exponential(2,m),x); tl=np.where(tl>=x,x-.5,tl)
    if kind=="one entry": tl=np.full(m,x.min()-rng.exponential(1))
    c[0]=0
    n=rng.integers(1,4,m)*int(rng.choice([1,1,1,1000,10**6])); law=str(rng.choice(["Normal","LogNormal"]))
    if law=="LogNormal":
        f=1. if loc<100 else 1e-3; x,tl=np.exp(x*f),np.where(np.isfinite(tl),np.exp(np.maximum(tl*f,-690)),-np.inf)
    else: u=float(rng.choice([1,1,1e-6,1e6])); x,tl=x*u,tl*(u if kind!="early start" else 1)
    return kind,law,x,c,tl,n
cnt=collections.Counter(); bad=[]; tim=[]; k=0; end=time.time()+secs; worst=collections.defaultdict(float)
while time.time()<end:
    k+=1; kind,law,x,c,tl,n=data()
    if not np.any(np.isfinite(tl)&((tl>0)|(law=="Normal"))) or np.any(tl>x) or not np.any(c==1): cnt["skip"]+=1; continue
    F=getattr(sp,law)
    def fit():
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: r=F.fit(x,c=c,n=n,tl=tl)
            except Exception as e: r=e
        return r,time.perf_counter()-t,sorted({str(z.message)[:60] for z in w if "Overflow" not in str(z.message)})
    a,ta,wa=fit(); keep=M_._without_a_search; M_._without_a_search=lambda m:None; b,tb,wb=fit(); M_._without_a_search=keep
    A=type(a).__name__ if isinstance(a,Exception) else ("direct " if a.optimizer=="direct" else "search ")+str(a.maximum); B=type(b).__name__ if isinstance(b,Exception) else str(b.maximum)
    cnt[f"{kind}: {A} | {B}"]+=1; tim.append((kind,A,B,len(x),ta,tb))
    if wa!=wb: bad.append((k,"warnings",kind,A,B,wa,wb))
    if isinstance(a,Exception)!=isinstance(b,Exception) or (B=="verified" and "direct verified"!=A and "search verified"!=A): bad.append((k,"label",kind,law,A,B,str(b)[:80] if isinstance(b,Exception) else ""))
    if A=="direct verified" and B=="verified":
        up=float(a.neg_ll()-b.neg_ll()); sz=max(abs(float(b.neg_ll())),n.sum())
        if up>1e-9*sz: bad.append((k,"lower than the search",kind,law,up,sz))
        if ta>2*tb and ta>.05: bad.append((k,"slower",kind,len(x),ta,tb))
    if A.startswith("direct"):
        mp.mp.dps=60; lg=mp.log if law=="LogNormal" else (lambda v:v)
        rows=[(lg(mp.mpf(float(y))), lg(mp.mpf(float(s))) if np.isfinite(s) and (law=="Normal" or s>0) else None,int(q),int(w)) for y,s,q,w in zip(x,tl,c,n)]
        mu,s=mp.mpf(float(a.params[0])),mp.mpf(float(a.params[1])); far=max([0]+[float((y-mu)/s) for y,_,_,_ in rows]+[float(abs((z-mu)/s)) for _,z,_,_ in rows if z is not None and abs((z-mu)/s)<200])
        d=int(80+far*far/4.6); 
        if d>1200: cnt["too far"]+=1; continue
        mp.mp.dps=d
        t=look(1/s,mu/s,rows); extra=sum(w*y for y,_,q,w in rows if q==0) if law=="LogNormal" else 0
        top=best(1/s,mu/s,rows)
        if top is None: bad.append((k,"no best",kind)); continue
        size=max(float(n.sum()),abs(float(t[0]+extra))); short=float(t[0]-top[2][0]); worst["short/size"]=max(worst["short/size"],short/size); off=abs(float(t[0]+extra-mp.mpf(float(a.neg_ll()))))/size; worst["value"]=max(worst["value"],off)
        if short>float(a.maximum_gap)*1.0001: bad.append((k,"gap",kind,law,short,float(a.maximum_gap)))
        if off>1e-10: bad.append((k,"value",kind,law,off))
        V=t[2]**-1; bb,aa=1/s,mu/s; J=mp.matrix([[-aa/bb**2,1/bb],[-1/bb**2,0]]); W=J*V*J.T; C=a.covariance()
        e=max(abs(float((mp.mpf(float(C[i,j]))-W[i,j])/mp.sqrt(W[i,i]*W[j,j]))) for i in(0,1) for j in(0,1)); worst["cov"]=max(worst["cov"],e)
        if e>1e-6: bad.append((k,"cov",kind,law,e,len(x)))
json.dump(dict(k=k,cnt=cnt,bad=bad,tim=tim),open(out,"w"),default=str)
print(sp.__file__,k,dict(worst)); [print("  ",a,b) for a,b in sorted(cnt.items())]; print(len(bad)); [print(b) for b in bad[:20]]
t=np.array([z[4] for z in tim]); u=np.array([z[5] for z in tim]); print("time",np.median(t),np.median(u),t.max(),u.max())
z=[(a[4]-a[5],a[4],a[5],a[0],a[3]) for a in tim if not a[1].startswith("direct")]; print("slowest beside search, not direct",max(z) if z else None, np.sum([q[1] for q in z])/max(1e-9,np.sum([q[2] for q in z])))

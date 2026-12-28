"""The direct Normal in windows against 120 digits. PART SECONDS OUT; seeds
fixed: 20261228, 2495, PART. For each fit worked out directly: the slope and
the second slopes at the reported place by the formulas in 120 digits (own),
Newton's decrement, how far the value is from the best, the value reported,
the covariance, and what the gap says."""
import sys,time,warnings,json,collections
# (mpmath is needed)
import numpy as np, mpmath as mp, surpyval as sp
M_=sys.modules["surpyval.univariate.parametric.fitters.mle"]
warnings.simplefilter("ignore"); mp.mp.dps=120
part,secs,out=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]
rng=np.random.default_rng([20261228,2495,part])
phi=lambda z: mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)
def chance(a,b):
    if a>0: a,b=-b,-a       # below the middle, where the tails are small numbers
    up=lambda z: mp.mpf(0) if z==-mp.inf else (mp.mpf(1) if z==mp.inf else mp.erfc(-z/mp.sqrt(2))/2)
    if b<=0 or a<=0: 
        # digits: enough for a tail of e^-(z^2/2)
        return up(b)-up(a)
def unit(mu,s,y,a,b,need=False):
    """-log density, slope in mu and s, and second slopes"""
    A=(a-mu)/s if mp.isfinite(a) else -mp.inf; B=(b-mu)/s if mp.isfinite(b) else mp.inf
    z=(y-mu)/s; P=chance(A,B)
    v=z*z/2+mp.log(s)+mp.log(mp.sqrt(2*mp.pi))+mp.log(P)
    pa=phi(A)/P if mp.isfinite(A) else mp.mpf(0); pb=phi(B)/P if mp.isfinite(B) else mp.mpf(0)
    A=A if mp.isfinite(A) else mp.mpf(0); B=B if mp.isfinite(B) else mp.mpf(0)
    m1=pa-pb; m2=1+A*pa-B*pb; m3=2*m1+A**2*pa-B**2*pb; m4=3*m2+A**3*pa-B**3*pb
    # h=mu/s^2,k=1/s^2: slopes in h: E y - y ; in k: -(E y^2 - y^2)/2
    Ey=mu+s*m1; Ey2=mu*mu+2*mu*s*m1+s*s*m2
    V=s*s*(m2-m1**2); C=s**3*(m3-m1*m2)+2*mu*V   # cov(y,y^2)
    # var y^2 = var(2 mu s z + s^2 z^2)
    Q=4*mu*mu*V+4*mu*s**3*(m3-m1*m2)+s**4*(m4-m2**2)
    return v,Ey-y,-(Ey2-y*y)/2,V,-C/2,Q/4
def look(mu,s,rows):
    t=[mp.mpf(0)]*6
    for y,a,b,n in rows:
        r=unit(mu,s,y,a,b); t=[p+n*q for p,q in zip(t,r)]
    return t
def digits(mu,s,rows):
    far=max([0]+[float(min(abs((e-mu)/s) for e in (a,b) if mp.isfinite(e))) if any(mp.isfinite(e) for e in(a,b)) else 0 for _,a,b,_ in rows])
    return int(min(6000,120+far*far/2/2.3+60))
def best(mu,s,rows):
    h,k=mu/s**2,1/s**2
    for _ in range(40):
        t=look(h/k,1/mp.sqrt(k),rows); g=mp.matrix([t[1],t[2]]); H=mp.matrix([[t[3],t[4]],[t[4],t[5]]]); d=mp.lu_solve(H,-g); lam2=-(g.T*d)[0]
        r=mp.mpf(1)
        while k+r*d[1]<=0: r/=2
        h,k=h+r*d[0],k+r*d[1]
        if abs(lam2)<mp.mpf(10)**-40: return h/k,1/mp.sqrt(k),look(h/k,1/mp.sqrt(k),rows)[0]
    return None
def data():
    m=int(rng.choice([2,3,5,8,20,60])); kind=str(rng.choice(["late","by","both","one window","narrow","far tail","even","gauge","near start","heaps"]))
    loc=float(rng.choice([0,5,-3,1e3])); x=loc+2*rng.normal(size=m)
    tl=np.full(m,-np.inf); tr=np.full(m,np.inf)
    L=rng.random(m)<rng.uniform(.2,1); R=rng.random(m)<rng.uniform(.2,1); g=lambda s: rng.exponential(s,m)
    if kind=="late": tl=np.where(L,x-g(1.5),tl)
    if kind=="by": tr=np.where(R,x+g(1.5),tr)
    if kind=="both": tl=np.where(L,x-g(2),tl); tr=np.where(R,x+g(2),tr)
    if kind=="one window": tl=np.full(m,x.min()-rng.exponential(1)); tr=np.full(m,x.max()+rng.exponential(1)) if rng.random()<.7 else tr
    if kind=="narrow": w=10.**rng.uniform(-6,0,m); u=rng.random(m); tl=x-u*w; tr=x+(1-u)*w
    if kind=="far tail": z=rng.exponential(1/rng.choice([5,20,60]),m); a=float(rng.choice([5,20,60])); x=loc+a+z; tl=np.full(m,loc+a) 
    if kind=="even": x=loc+rng.random(m); tl=np.full(m,loc); tr=np.full(m,loc+1.)
    if kind=="gauge": x=np.round(x,int(rng.integers(0,2))); tl=np.where(L,x-rng.integers(1,4,m),tl); tr=np.where(R,x+rng.integers(1,4,m),tr)
    if kind=="near start": tl=x-10.**rng.uniform(-9,0,m)
    if kind=="heaps": x=loc+rng.choice([0,3,3.001],m); tl=x-g(1); 
    n=rng.integers(1,4,m)*int(rng.choice([1,1,1,1000,10**6]))
    law=str(rng.choice(["Normal","LogNormal"])); 
    if law=="LogNormal": 
        f=1. if loc<100 else 1e-3; x,tl,tr=np.exp(x*f),np.where(np.isfinite(tl),np.exp(tl*f),-np.inf),np.exp(tr*f)
    else:
        u=float(rng.choice([1,1,1e-9,1e9])); x,tl,tr=x*u,tl*u,tr*u
    return kind,law,x,tl,tr,n
cnt=collections.Counter(); bad=[]; tim=[]; k=0; end=time.time()+secs; worst=collections.defaultdict(float)
while time.time()<end:
    k+=1; kind,law,x,tl,tr,n=data()
    if not (np.all(np.isfinite(x)) and np.all(tl<=x) and np.all(tr>=x) and np.all(tr>tl)): cnt["skip"]+=1; continue
    F=getattr(sp,law)
    def fit():
        t=time.perf_counter()
        try: r=F.fit(x,n=n,tl=tl,tr=tr)
        except Exception as e: r=e
        return r,time.perf_counter()-t
    a,ta=fit(); keep=M_._without_a_search; M_._without_a_search=lambda m:None; b,tb=fit(); M_._without_a_search=keep
    A=type(a).__name__ if isinstance(a,Exception) else ("direct " if a.optimizer=="direct" else "search ")+str(a.maximum)
    B=type(b).__name__ if isinstance(b,Exception) else str(b.maximum)
    cnt[f"{kind}: {A} | {B}"]+=1; tim.append((kind,A,B,len(x),ta,tb))
    if A.startswith("direct"):
        lg=mp.log if law=="LogNormal" else (lambda v:v)
        rows=[(lg(mp.mpf(float(y))), lg(mp.mpf(float(p))) if np.isfinite(p) and (law=="Normal" or p>0) else -mp.inf, lg(mp.mpf(float(q))) if np.isfinite(q) else mp.inf, int(c)) for y,p,q,c in zip(x,tl,tr,n)]
        mu,s=mp.mpf(float(a.params[0])),mp.mpf(float(a.params[1])); mp.mp.dps=digits(mu,s,rows)
        if mp.mp.dps>1500: cnt["too far for the check"]+=1; mp.mp.dps=120; continue
        t=look(mu,s,rows); extra=sum(int(c)*lg(mp.mpf(float(y))) for y,c in zip(x,n)) if law=="LogNormal" else 0
        N=float(n.sum()); size=max(N,abs(float(t[0]+extra)))
        off=abs(float(t[0]+extra-mp.mpf(float(a.neg_ll()))))/size
        top=best(mu,s,rows)
        if top is None: bad.append((k,"no best found",kind)); mp.mp.dps=120; continue
        short=float(t[0]-top[2]); worst["short/size"]=max(worst["short/size"],short/size); worst["value/size"]=max(worst["value/size"],off)
        if short>float(a.maximum_gap)*1.0001: bad.append((k,"further below than the gap",kind,law,short,float(a.maximum_gap),size))
        if off>1e-10: bad.append((k,"value",kind,law,off))
        # covariance in mu,s
        H=mp.matrix([[t[3],t[4]],[t[4],t[5]]]); V=H**-1; hh,kk=mu/s**2,1/s**2
        J=mp.matrix([[1/kk,-hh/kk**2],[0,-mp.mpf(1)/2*kk**(-mp.mpf(3)/2)]]); W=J*V*J.T
        try:
            C=a.covariance(); e=max(abs(float((mp.mpf(float(C[i,j]))-W[i,j])/mp.sqrt(W[i,i]*W[j,j]))) for i in(0,1) for j in(0,1)); worst["cov"]=max(worst["cov"],e)
            if e>1e-5: bad.append((k,"cov",kind,law,e,len(x)))
            sds=[float(abs(mp.mpf(float(a.params[0]))-top[0])/mp.sqrt(W[0,0])),float(abs(s-top[1])/mp.sqrt(W[1,1]))]; worst["off in se"]=max(worst["off in se"],*sds)
        except Exception as err: bad.append((k,"cov refused",kind,law,str(err)[:80]))
        mp.mp.dps=120
    if B=="verified" and "verified" not in A or (isinstance(a,Exception)!=isinstance(b,Exception)): bad.append((k,"worse label",kind,law,A,B))
    if A.endswith("verified") and "unv" not in A and B=="verified":
        up=float(a.neg_ll()-b.neg_ll()); sz=max(abs(float(b.neg_ll())),n.sum())
        if up>1e-9*sz: bad.append((k,"lower than the search",kind,law,up,sz))
        if ta>3*tb and ta>.05: bad.append((k,"slower",kind,law,len(x),ta,tb))
json.dump(dict(k=k,cnt=cnt,bad=bad,tim=tim,worst=worst),open(out,"w"),default=str)
print(sp.__file__,k,dict(worst)); [print("  ",a,b) for a,b in sorted(cnt.items())]; print(len(bad)); [print(b) for b in bad[:25]]
t=np.array([z[4] for z in tim]); u=np.array([z[5] for z in tim]); print("time",np.median(t),np.median(u),t.max(),u.max())

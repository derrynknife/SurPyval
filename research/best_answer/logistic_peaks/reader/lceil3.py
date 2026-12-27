"""Members of my own beyond each edge and in boxes, the likelihood from the
definition in 40 digits on the logs of the ages as the computer has them, beside
the bounds.  In each box the highest of its corners, edge points, random points and
an ascent.  python lceil.py FIRST LAST"""
import sys,numpy as np,mpmath as mp,surpyval as sp; from collections import Counter
from surpyval.univariate.parametric.fitters import _logistic_ceiling as C,_logistic_peaks as P
mp.mp.dps=40; np.seterr(all="ignore"); M=mp.mpf; inf=np.inf
def data(r,kind):
    n=int(r.integers(3,9)); x=np.exp(r.uniform(-3,6,n)) if r.random()<.5 else np.exp(r.uniform(0,.05,n))*r.choice([1,1e5]); c=r.choice([-1,0,1,2],n) if kind=="any" else np.full(n,{"found":-1,"running":1,"range":2,"exact":0}[kind])
    sp_=np.where(r.random(n)<.5,1.4,1+10.**-r.uniform(1,7,n)); X=np.c_[x,np.where(c==2,x*sp_,x)]
    tl=np.where(r.random(n)<.7,x*(1-10**r.uniform(-4,0,n)),0.); tr=np.where(r.random(n)<.5,X[:,1]*(1+10**r.uniform(-4,1,n)),inf); w=np.round(10**r.uniform(0,r.choice([.5,6]),n))
    if r.random()<.2: tl=np.where((c==2),x,tl)          # the range starts with its window
    e=(r.random(n)<.6)&(c==0); tr=np.where(e,x,tr)      # failures at the end of their own window
    return dict(x=X,c=c,n=w,tl=tl,tr=tr)
def own(D,A):
    """log-likelihood at (b,a) of Ages' scale; y=(log t-middle)/wide in exact arithmetic on the floats"""
    lg=lambda t: M(-1)*mp.inf if t==0 else (mp.inf if t==inf else mp.log(M(float(t)))); Y=lambda t: lg(t) if t in(0,inf) else (lg(t)-M(A.middle))/M(A.wide)
    R=[]
    for (p,q),c,n,l,r in zip(D["x"],D["c"],D["n"],D["tl"],D["tr"]):
        if c==1: p,q=p,r
        if c==-1: p,q=l,q
        R.append((int(c),Y(p),Y(q),Y(l),Y(r),int(n),lg(p) if c==0 else 0))
    def lF(z): return -mp.log1p(mp.exp(-z)) if z>-1e4 else z
    def gap(lo,hi,b,a):   # log(F(hi)-F(lo))
        if lo==-mp.inf and hi==mp.inf: return M(0)
        if lo==-mp.inf: return lF(b*hi-a)
        if hi==mp.inf: return lF(a-b*lo)
        return lF(b*hi-a)+lF(a-b*lo)+mp.log(-mp.expm1(-b*(hi-lo)))
    def f(b,a):
        b,a=M(b),M(a); t=M(0)
        for c,p,q,l,r,n,lx in R:
            if c==0: z=b*p-a; v=mp.log(b/M(A.wide))+lF(z)+lF(-z)-lx
            else: v=gap(p,q,b,a)
            t+=n*(v-gap(l,r,b,a))
        return t
    return f
low=Counter(); miss=[]; tight={}; tried=Counter()
def see(kind,seed,bound,f,b,a):
    v=f(b,a); room=float(M(float(bound))-v); tried[kind]+=1
    if not np.isfinite(bound): tried[kind+" infinite"]+=1; return
    rel=room/max(1.,abs(float(v))); tight[kind]=min(tight.get(kind,inf),rel)
    if room<0: miss.append((kind,seed,float(b),float(a),float(bound),float(v),room))
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([seed,140]); D=data(r,("any","any","any","found","running","range","exact")[seed%7])
    try: A=P.ages_of(sp.LogLogistic,sp.SurpyvalData(**D))
    except Exception as e: tried[type(e).__name__]+=1; continue
    if A is None or not len(A.y): tried["not covered"]+=1; continue
    f=own(D,A); q=float(P.likelihood(A,1.3,.2)[0]); d=abs(float(f(1.3,.2))-q)/max(1,abs(q)); tight["package likelihood off"]=max(tight.get("package likelihood off",0),d)
    pl=float(r.uniform(-.6,.6)); s=C._sum_of(A,pl); m=4
    b=np.exp(r.uniform(-5,9,m)); h=b*r.uniform(.01,.97,m)*10.**-r.integers(0,6,m); a=r.uniform(-1.2,1.2,m)*(b*.8+8); k=10.**r.uniform(-6,1.8,m)
    # near the best member, where a bound is tight
    g=np.exp(np.linspace(-4,9,60)); G=P.likelihood(A,np.repeat(g,41),np.repeat(g,41)*np.tile(np.linspace(-.7,.7,41),60)); j=int(np.nanargmax(np.where(np.isfinite(G),G,-inf))); b[0]=np.repeat(g,41)[j]; a[0]=b[0]*np.tile(np.linspace(-.7,.7,41),60)[j]-b[0]*pl; h[0]=b[0]*10.**-r.uniform(.3,6); k[0]=max(1.,b[0])*10.**-r.uniform(.3,6)
    top,mid=C._over_boxes(s,b,h,a,k)
    for i in range(m):
        x=np.r_[-1,-1,1,1,0,r.uniform(-1,1,200),np.full(20,1.),np.full(20,-1.),r.uniform(-1,1,40)]; y=np.r_[-1,1,-1,1,0,r.uniform(-1,1,200),r.uniform(-1,1,40),np.full(20,1.),np.full(20,-1.)]
        V=P.likelihood(A,b[i]+h[i]*x,a[i]+k[i]*y+(b[i]+h[i]*x)*pl); u=int(np.nanargmax(np.where(np.isfinite(V),V,-inf))); X,Yv=x[u],y[u]; st=.1
        for _ in range(60):
            tx,ty=np.clip(X+st*r.normal(size=30),-1,1),np.clip(Yv+st*r.normal(size=30),-1,1); W=P.likelihood(A,b[i]+h[i]*tx,a[i]+k[i]*ty+(b[i]+h[i]*tx)*pl); w=int(np.nanargmax(np.where(np.isfinite(W),W,-inf)))
            if W[w]>V[u]: X,Yv=tx[w],ty[w]; V[u]=W[w]
            else: st*=.7
        B=M(float(b[i]))+M(float(h[i]))*M(float(X)); see("box",seed,top[i],f,B,M(float(a[i]))+M(float(k[i]))*M(float(Yv))+B*M(pl))
        if float(mid[i])>float(f(M(float(b[i])),M(float(a[i]))+M(float(b[i]))*M(pl)))+0: miss.append(("middle",seed))
    for b0 in (1e-3,.1,1.):
        T=C._small(s,b0)
        for _ in range(4): B=M(b0*float(r.random()**2+0) if r.random()<.6 else b0); see("small b",seed,T,f,B,M(float(r.normal()*8)))
    L=C._large(s)
    for b1 in (3.,60.,3e3):
        T=C._above(s,L,b1)
        for _ in range(4):
            B=b1*float(np.exp(r.exponential(.7)*(r.random()<.7))); u=float(r.choice(A.y))+float(r.normal())*3/B; see("large b",seed,T,f,M(B),M(B)*M(u))
    b=np.exp(r.uniform(-5,8,3)); h=b*r.uniform(.001,.97,3)
    for far in (.5,8.,30.):
        T=C._beside(s,b,h,far)
        for i in range(3):
            for one in (0,-1):
                X=float(r.choice([-1.,1.,r.uniform(-1,1)])); B=M(float(b[i]))+M(float(h[i]))*M(X); e=M(float(s.y[one]))*B; z=far+float(r.exponential(4)*(r.random()<.5)); see("beside",seed,T[i],f,B,(e-z if one==0 else e+z)+B*M(pl))
print(dict(tried)); print("least room, share of the value:",{k:float("%.3g"%v) for k,v in tight.items()}); print("misses",len(miss)); [print(" ",*x) for x in miss[:12]]

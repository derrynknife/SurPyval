"""No grid: one convergent sum says how many level points there are, weighted ones where; each is then polished and is real or not."""
from common import *
def ring(d,v0,v1,high,N):
    """upper half of an ellipse with foci v0, v1 and that height: bG, its slope, dv; the best scale followed up from the axis"""
    half,mid=.5*(v1-v0),.5*(v0+v1); s=np.arcsinh(high/half); th=np.pi*(np.arange(N)+.5)/N; v=mid+half*np.cosh(s+1j*th); dv=half*np.sinh(s+1j*th)*1j
    x=np.clip(v.real,v0-high,v1+high); f=d.quick(shape(x)).astype(complex); f0=f; b0=shape(x)+0j; k=max(1,int(np.ceil(high/.15))); ok=np.ones(N,bool)
    for j in range(1,k+1):
        u=x+1j*v.imag*j/k; b=shape(u)
        if j==1: q=d.all(f,b0); f1=f-q[4]/q[3]*(b-b0)
        else: f1=2*f-f0
        f0=f; f=d.newton(f1,b,4); ok&=d.last<1e-7
    g,dg=d.G(f,b); j=dshape(v); return (v-mid)/half,b*g,(b*dg+g)*j,dv/half,ok.all(),half,mid
FLOOR=1e-12   # next to this share of the data the slope cannot be told from rounding
def sums(d,v0,v1,high,N,m):
    y,g,dg,dy,ok,half,mid=ring(d,v0,v1,high,N)
    if not ok: return None
    if np.abs(g).min()<FLOOR*d.tot: return "noise"
    t=dg/g*half*dy; return np.array([(y**k*t).imag.sum()/N for k in range(m)])   # (1/2 pi i) x whole loop, by symmetry
def places(s):
    """the n points whose power sums are s[1:n+1] (Newton's identities), in [-1, 1] units"""
    n=len(s)-1; e=[1.]
    for k in range(1,n+1): e.append(sum((-1)**(i-1)*e[k-i]*s[i] for i in range(1,k+1))/k)
    return np.roots([(-1)**k*e[k] for k in range(n+1)])
def polish(d,v0):
    """Newton on the two slopes at once from a complex place"""
    v=complex(v0); f=d.newton(d.real(shape(np.array([v.real]))).astype(complex),shape(np.array([v.real+.5j*v.imag])),6); f=d.newton(f,shape(np.array([v])),6)
    for _ in range(40):
        b=shape(np.array([v])); g,dg=d.G(f,b); st=(g/dg/dshape(np.array([v])))[0]
        if abs(st)>.3: st*=.3/abs(st)
        v-=st; f=d.newton(f,shape(np.array([v])),4)
        if abs(st)<1e-13: break
    return v
def count_by_sums(d,v0,v1):
    log=[]; used=0
    for high in (.5,.25,.12,.06,.03,.015):
        last=None; N=32
        while N<=4096:
            s=sums(d,v0,v1,high,N,16); used+=N
            if s is None or not np.isfinite(s[0]): break
            n=int(round(s[0])); 
            if last is not None and abs(s[0]-n)<1e-5 and abs(last-n)<1e-2 and 0<=n<=14: break
            last=s[0]; N*=2
        else: s=None
        log.append((high,N,None if s is None else round(float(s[0]),6)))
        if s is None or not np.isfinite(s[0]): continue
        if n==0: return [],0,log,used
        z=.5*(v0+v1)+.5*(v1-v0)*places(s[:n+1]); p=np.array([polish(d,q) for q in z]); real=np.abs(p.imag)<1e-9; r=np.sort(p.real[real])
        # every one found, none twice, ghosts in pairs
        far=all(abs(a-b)>1e-7 for i,a in enumerate(p) for b in p[:i]); inside=((p.real>v0-high)&(p.real<v1+high)).all()
        if far and inside and (~real).sum()%2==0: return list(r),n,log,used
    return None,None,log,used
def job(a):
    kind,seed=a; r=np.random.default_rng([kind,seed,int(sys.argv[4])]); d0=None
    while d0 is None: d0=lp(r) if kind==2 else (mixed if kind else groups)(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); np.seterr(all="ignore")
        try: m=sp.Weibull.fit(**d0); q=m.solution.count_optima(); m._ensure_surv_data(); cu=curve_of(m.dist,m.surv_data); pk=[m.params,*(q_.params for q_ in m.other_peaks)]; e=_first(cu,[member_at(cu,p)[0] for p in pk])
        except Exception as x: return "no fit",str(x)[:40]
        if isinstance(e,str) or q.how!="exactly": return "not proven",str(e)[:40]
        d=D3(d0); lo=e[0] if e[0]>0 else 1e-3; x,g,dg,f,i,j=window(d,v_of(lo*d.S/cu.wide),v_of(e[1]*d.S/cu.wide)); t=time.perf_counter(); r,n,log,used=count_by_sums(d,x[i],x[j]); ms=1e3*(time.perf_counter()-t)
        if r is None: return "open",(kind,seed),log
        top=r[(0 if g[i]>0 else 1)::2]; off=max((min(abs(p[1]*d.S-shape(u)) /shape(u) for p in pk) for u in top),default=0); return "done",(kind,seed),q.number,len(top),n-len(r),log,used,ms,off
from hold import _first
if __name__=="__main__":
    A=[(int(sys.argv[1]),s) for s in range(int(sys.argv[2]),int(sys.argv[3]))]
    with Pool(4) as P: R=P.map(job,A,chunksize=4)
    D_=[r for r in R if r[0]=="done"]; print("kind",sys.argv[1],Counter(r[0] for r in R),"right",sum(r[2]==r[3] for r in D_),"of",len(D_),"by peaks",Counter(r[2] for r in D_),"with ghosts",sum(r[4]>0 for r in D_)); print("  points",np.percentile([r[6] for r in D_],[50,95,100]),"ms",np.percentile([r[7] for r in D_],[50,95,100]).round(0),"place of a peak off by at most",f"{max(r[8] for r in D_ if r[2]==r[3]):.1e}")
    for r in [r for r in R if r[0]=="open"][:4]+[r for r in D_ if r[2]!=r[3]][:4]: print("  ",r)

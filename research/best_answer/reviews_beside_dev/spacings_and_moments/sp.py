"""One-sample fits by spacings (searched and direct): is every "verified" within 1e-6 of the best? The log product of spacings in 40
digits: Newton's gain from the fit, and searches from other starts. sp.py PART OF"""
import numpy as np,surpyval as sp,warnings,sys,collections,mpmath as mp,time
from scipy.optimize import minimize
warnings.simplefilter("ignore"); mp.mp.dps=40; INF=np.inf; M=mp.mpf
def N(z): return mp.erfc(-z/mp.sqrt(2))/2,mp.erfc(z/mp.sqrt(2))/2,-z*z/2-mp.log(2*mp.pi)/2
def law(nm,x,p): # failed, left, log density in x
    x=M(x)
    if nm in("Exponential","Rayleigh","Weibull"):
        a,b=(1/p[0],M(1)) if nm=="Exponential" else (p[0]*mp.sqrt(2),M(2)) if nm=="Rayleigh" else p
        if x<=0: return M(0),M(1),-mp.inf
        H=(x/a)**b; return -mp.expm1(-H),mp.exp(-H),mp.log(b/a)+(b-1)*mp.log(x/a)-H
    if nm=="Uniform":
        a,b=p; 
        if x<a: return M(0),M(1),-mp.inf
        if x>b: return M(1),M(0),-mp.inf
        return (x-a)/(b-a),(b-x)/(b-a),-mp.log(b-a)
    if nm=="BirnbaumSaunders":
        q=dict(zip(NM[nm],p)); b,a=q["beta"],q["alpha"]
        if x<=0: return M(0),M(1),-mp.inf
        z=(mp.sqrt(x/b)-mp.sqrt(b/x))/a; F,S,l=N(z); return F,S,l+mp.log((mp.sqrt(x/b)+mp.sqrt(b/x))/(2*a*x))
    if nm=="LogNormal":
        if x<=0: return M(0),M(1),-mp.inf
        F,S,l=N((mp.log(x)-p[0])/p[1]); return F,S,l-mp.log(x*p[1])
    F,S,l=N((x-p[0])/p[1]); return F,S,l-mp.log(p[1])
NM={n:list(getattr(sp,n).parameter_names) for n in "Exponential Rayleigh Weibull Uniform BirnbaumSaunders LogNormal Normal".split()}
def value(nm,p,g,x,c,n,w):
    def F(v): return law(nm,M(float(v))-g,p)
    z=(M(0),M(1),0); o=(M(1),M(0),0); lo=F(w[0]) if np.isfinite(w[0]) else z; hi=F(w[1]) if np.isfinite(w[1]) else o
    d=lambda A,B:(B[0]-A[0]) if A[0]<.5 else A[1]-B[1]
    den=d(lo,hi)
    if den<=0:return -mp.inf
    pr=lo;t=M(0)
    f=c==0
    for v in np.unique(x[f]):
        q=F(v); s=d(pr,q); k=int(n[f&(x==v)].sum())
        if s<=0: return -mp.inf
        t+=mp.log(s/den)+(k-1)*(q[2]-mp.log(den)) if k>1 else mp.log(s/den); pr=q
    s=d(pr,hi)
    if s<=0:return -mp.inf
    t+=mp.log(s/den)
    for v,cc,k in zip(x,c,n):
        if cc:
            s=d(F(v),hi) if cc==1 else d(lo,F(v))
            if s<=0:return -mp.inf
            t+=int(k)*mp.log(s/den)
    return t
def free(nm): return [q in("mu",) or nm=="Uniform" for q in NM[nm]]
def best(nm,p0,g0,off,fix,x,c,n,w,scale):
    """best value found, from the fit and from five others"""
    pos=[not f for f in free(nm)]; hold=[q in fix for q in NM[nm]]; mn=float(x[c==0].min())
    def un(t):
        t=list(t); p=[]
        for i,q in enumerate(NM[nm]):
            if hold[i]: p.append(M(float(fix[q])))
            else:
                v=t.pop(0); p.append(M(p0[i])*mp.exp(M(float(v))) if pos[i] else M(p0[i])+M(float(v))*scale)
        g=M(g0)-(M(mn)-M(g0))*mp.expm1(M(float(t.pop(0)))) if off else M(0); return p,g
    k=sum(not h for h in hold)+off; z=np.zeros(k); at=value(nm,*un(z),x,c,n,w)
    if not mp.isfinite(at): return at,None
    f=lambda t: float(min(-(value(nm,*un(t),x,c,n,w)-at),M(1e12))) if k else 0
    top=0.
    if k:
        for s in range(3):
            r=minimize(f,np.random.default_rng([5,s]).normal(size=k)*.5*(s>0),method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-10,maxiter=250*k)); top=max(top,-r.fun)
    return at,top
def data(i,nm):
    r=np.random.default_rng([271226,i,len(nm)]); m=int(r.choice([1,2,3,5,12,40])); u=r.uniform(size=m)
    x={"Exponential":lambda:-np.log(u)*10,"Rayleigh":lambda:10*np.sqrt(-2*np.log(u)),"Uniform":lambda:3+7*u}.get(nm,lambda:10*np.exp(r.normal(size=m)*r.choice([.05,.5,1.5])))()
    if nm=="Normal": x=x-10
    unit=10.**r.choice([0,0,0,-12,12,-150,150]); x=x*unit
    rd=r.uniform()<.35
    if rd: x=np.round(x/unit)*unit; x=np.where(x==0,unit,x)
    n=r.integers(1,4,m) if r.uniform()<.3 else np.ones(m,int); n=n*int(r.choice([1,1,1,1000]))if r.uniform()<.3 else n
    c=np.zeros(m,int); kind=r.choice(["none","right","left","both"],p=[.5,.25,.1,.15])
    if kind!="none" and m>1:
        q=r.uniform(size=m); c=np.where(q<.35,{"right":1,"left":-1,"both":1}[kind],0); 
        if kind=="both": c=np.where(q>.75,-1,c)
        if (c==0).sum()==0:c[0]=0
    w=(-INF,INF); q=r.uniform()
    if q<.12: w=(float(x.min()-.3*abs(x.min())),INF)
    elif q<.24: w=(-INF,float(x.max()+.4*abs(x.max())))
    elif q<.3: w=(float(x.min()-.3*abs(x.min())),float(x.max()+.4*abs(x.max())))
    off=bool(r.uniform()<.25) and nm not in("Uniform","Normal"); fix={}
    if r.uniform()<.25 and len(NM[nm])==2:
        q=NM[nm][int(r.integers(2))]; v={"alpha":10*unit,"beta":1.3,"mu":10*unit,"sigma":5*unit,"a":0.,"b":0.}[q]
        if nm=="BirnbaumSaunders": v={"alpha":.8,"beta":10*unit}[q]
        if nm=="LogNormal": v={"mu":np.log(10*unit),"sigma":.9}[q]
        if nm=="Uniform": v=float(x.min()-.1*abs(x.min())) if NM[nm].index(q)==0 else float(x.max()*1.1)
        fix={q:v}
    return x,c,n,w,off,fix,unit
if __name__=="__main__":
    P,Q=map(int,sys.argv[1:3]); C=collections.Counter(); bad=[]; T=[]
    for i in range(P,1400,Q):
        nm=list(NM)[i%7]; x,c,n,w,off,fix,unit=data(i,nm); kw={}
        if np.isfinite(w[0]): kw["tl"]=w[0]
        if np.isfinite(w[1]): kw["tr"]=w[1]
        t0=time.time()
        try: m=getattr(sp,nm).fit(x,c,n,how="MPS",offset=off,fixed=fix or None,**kw)
        except Exception as e: C[nm,"refused",type(e).__name__]+=1; continue
        T.append(time.time()-t0); s=m.maximum; k=m.maximum_check(); C[nm,s,k.status]+=1
        if s in("verified","proven") or k.status=="proven":
            o=np.argsort(x,kind="stable")
            p=[M(float(v)) for v in m.params]; g=M(float(getattr(m,"gamma",0) or 0)) if off else M(0)
            at,top=best(nm,p,g,off,fix,x,c,n,w,unit*10)
            if top is None or top>1.1e-6: bad.append(1); print("BAD",i,nm,s,k.status,k.theorem,"gain",top,"unit",unit,"off",off,"fix",fix,"w",w,"m",x.size,"p",m.params,float(g),flush=True)
        if (s in("verified","proven"))!=(k.status=="proven"): C["differ",nm,s,k.status]+=1
    for a in sorted(C.items(),key=str): print(*a)
    print("bad",len(bad),"slowest fit",max(T))

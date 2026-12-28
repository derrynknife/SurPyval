# formulas beside the general way and beside many digits; every family, kind of row, one or two sided windows, offset, hazard ratio. seeds first
import warnings,collections,numpy as np,surpyval as sp,mpmath as mp,time,sys; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _far_windows as F
mp.mp.dps=80; C=collections.Counter(); W=0; bad=[]; T=[0,0]
def LG(nm,p,x):  # (log S, log F, log f) in many digits
    a,b=map(mp.mpf,map(float,p)); x=mp.mpf(float(x))
    if x==mp.inf: return -mp.inf,mp.mpf(0),None
    if x==-mp.inf or (nm in("Weibull","LogNormal","LogLogistic") and x<=0): return mp.mpf(0),-mp.inf,None
    if nm=="Weibull": h=(x/a)**b; return -h,mp.log(-mp.expm1(-h)),mp.log(b/x)+b*mp.log(x/a)-h
    if nm=="LogLogistic": z=b*mp.log(x/a); j=mp.log(b/x)
    elif nm=="LogNormal": z=(mp.log(x)-a)/b; j=-mp.log(b*x)
    else: z=(x-a)/b; j=-mp.log(b)
    if nm=="Gumbel": h=mp.e**z; return -h,mp.log(-mp.expm1(-h)),j+z-h
    if nm=="GumbelLEV": h=mp.e**-z; return mp.log(-mp.expm1(-h)),-h,j-z-h
    if "Logistic" in nm: return -mp.log1p(mp.e**z),-mp.log1p(mp.e**-z),j-z-2*mp.log1p(mp.e**-z)
    q=lambda t: mp.log(mp.erfc(t/mp.sqrt(2))/2) if t<4000 else -t*t/2-mp.log(t)-mp.log(2*mp.pi)/2+mp.log(sum(c/t**k for c,k in((1,0),(-1,2),(3,4),(-15,6),(105,8))))
    return q(z),q(-z),j-z*z/2-mp.log(2*mp.pi)/2
def exact(nm,p,d,g,hr):
    tot=mp.mpf(0); pl=lambda x:LG(nm,p,x-g)
    def between(lo,hi):  # log[S(lo)^hr - S(hi)^hr]
        A,B=hr*pl(lo)[0],hr*pl(hi)[0]
        if hr==1 and A>-1e-30: # near the start: by F
            a,b=pl(lo)[1],pl(hi)[1]; return b+mp.log(-mp.expm1(a-b)) if a>-mp.inf else b
        if B==-mp.inf: return A
        return A+mp.log(-mp.expm1(B-A))
    for x,c,n,(l,r) in zip(d.x,d.c,d.n,d.t):
        x=np.atleast_1d(x); lo,hi=(x[0],x[-1])
        v=(mp.log(hr)+(hr-1)*pl(lo)[0]+pl(lo)[2]) if c==0 else between(lo,r) if c==1 else between(l,hi) if c==-1 else between(lo,hi)
        tot+=int(n)*(v-between(l,r))
    return -tot
f=F.ll_far_out; used=[0]; mode=[1]
def spy(*a):
    if not mode[0]: return None
    v=f(*a); used[0]+= v is not None; return v
F.ll_far_out=spy; end=time.time()+float(sys.argv[1])
for s in range(10**6):
    if time.time()>end: break
    r=np.random.default_rng([125,s]); nm=("Weibull","Gumbel","GumbelLEV","Normal","LogNormal","Logistic","LogLogistic")[s%7]; D=getattr(sp,nm); n=int(r.integers(1,6)); U=10**r.uniform(-3,3); a=r.uniform(1,3,n); b=a+10**r.uniform(-4,.3,n); u=r.uniform(.05,.95,(2,n)); u.sort(axis=0); lo,hi=a+(b-a)*u[0],a+(b-a)*u[1]; c=r.choice([0,1,-1,2],n)
    tl=np.where(r.random(n)<.8,a,-np.inf); tr=np.where(r.random(n)<.8,b,np.inf); g=0. if s%5 else .3; k=(U if s%2 else 1.)
    X=np.c_[lo,np.where(c==2,hi,lo)]*k; d=sp.SurpyvalData(X if (c==2).any() else X[:,0],c=c,n=r.integers(1,4,n),t=np.c_[tl,tr]*k)
    far=10**r.uniform(2,5); side=r.random()<.5; log=nm in("Weibull","LogNormal","LogLogistic"); m=(r.uniform(.2,.7) if side else r.uniform(4,6))
    if nm in("Weibull","LogLogistic"): p=(m*k,(np.log(far)*3 if nm=="Weibull" and side else far))
    elif nm=="LogNormal": p=(np.log(m*k),1/far)
    else: p=(m*k,k/(np.log(far)*3 if (nm=="Gumbel" and side) or (nm=="GumbelLEV" and not side) else far))
    hr=1. if s%3 else 1.7; used[0]=0; mode[0]=1; t=time.perf_counter(); v=float(D._neg_ll_func(d,*p,g*k,0.,1.,hr=hr)); t1=time.perf_counter(); 
    if not used[0]: C["not far"]+=1; continue
    mode[0]=0; w=float(D._neg_ll_func(d,*p,g*k,0.,1.,hr=hr)); T[0]+=t1-t; T[1]+=time.perf_counter()-t1
    try: e=exact(nm,p,d,g*k,hr)
    except Exception as ex: C["no exact",type(ex).__name__]+=1; continue
    rel=lambda q: float(abs(mp.mpf(q)-e)/max(1,abs(e))) if np.isfinite(q) else np.inf
    C["compared"]+=1
    if not np.isfinite(v) and not np.isfinite(w): C["both without a value (hr %g, side %s)"%(hr,side)]+=1; continue
    if np.isfinite(v)!=np.isfinite(w): bad.append((s,nm,"ONE HAS A VALUE",v,w,mp.nstr(e,12),"hr",hr)); continue
    if not mp.isfinite(e): C["my many digits have no value"]+=1; continue
    W=max(W,rel(v)); M=globals().setdefault("M",[0]); M[0]=max(M[0],rel(w))
    if rel(v)>1e-10 or rel(v)>100*rel(w)+1e-12: bad.append((s,nm,"side",side,"hr",hr,"new %.17g old %.17g exact %s"%(v,w,mp.nstr(e,15)),"%.1e %.1e"%(rel(v),rel(w))))
print(C,"greatest error new %.1e old %.1e"%(W,M[0]),"time new %.2f old %.2f"%tuple(T)); print(len(bad)); [print(b) for b in bad[:14]]

"""Regressions whose searches need many steps, chosen before the branch with
fewer steps was looked at. One line a fit: verdict, likelihood, estimates,
warnings, time. `python hard.py PART OF`; seeds fixed first."""
import json,sys,time,warnings,signal,numpy as np,surpyval as sp
part,of=int(sys.argv[1]),int(sys.argv[2])
# (a file of lines already done, to go on after a stop)
DONE={json.loads(v)[0] for v in open(sys.argv[3]) if v.endswith("]\n")} if len(sys.argv)>3 else set()
F={"WPH":sp.PH(sp.Weibull),"WAFT":sp.AFT(sp.Weibull),"LNAFT":sp.AFT(sp.LogNormal),"LLPO":sp.PO(sp.LogLogistic),"GPH":sp.PH(sp.Gamma),"LNPO":sp.PO(sp.LogNormal),"GoPH":sp.PH(sp.Gompertz),"EWPH":sp.PH(sp.ExpoWeibull),"LLPH":sp.PH(sp.LogLogistic),"GAFT":sp.AFT(sp.Gamma)}
def lives(r,Z,b,k=1.7): return 100*r.weibull(k,len(Z))*np.exp(-Z@b/k)
def cases():
    # many units
    for s in range(3):
        r=np.random.default_rng([61,1,s]); n=[3000,10000,30000][s]; Z=r.normal(size=(n,3)); yield f"many {n}",Z,lives(r,Z,np.array([.5,-.3,.1])),.3,r
    # many covariates, some nearly the same
    for s in range(8):
        r=np.random.default_rng([61,2,s]); p=[5,8,12,20,30,6,10,15][s]; n=40*p; Z=r.normal(size=(n,p)); 
        if s%2: Z[:,1]=Z[:,0]+r.normal(size=n)*10.**-(s//2+1)
        yield f"covariates {p}{' alike' if s%2 else ''}",Z,lives(r,Z,r.normal(0,.4,p)),.3,r
    # scales far apart
    for s in range(8):
        r=np.random.default_rng([61,3,s]); p=5; n=200; Z=r.normal(size=(n,p)); b=r.normal(0,.5,p); x=lives(r,Z,b); yield f"scales {s}",Z*10.**r.integers(-6,8,p)+(1e4*(s%2)),x,.3,r
    # skewed covariates, strong effects, few failures
    for s in range(8):
        r=np.random.default_rng([61,4,s]); p=6; n=150; Z=np.exp(r.normal(0,1.5,(n,p))); yield f"skewed {s}",Z,lives(r,(Z-Z.mean(0))/Z.std(0),r.normal(0,1,p)),[.3,.9][s%2],r
    # nearly separated groups
    for s in range(8):
        r=np.random.default_rng([61,5,s]); n=120; g=r.integers(0,2,(n,5)).astype(float); g[:,0]=(np.arange(n)<n//2); x=lives(r,g,np.array([-6.,.5,-.5,.2,0])); yield f"apart {s}",g,x,.6,r
    # correlated powers of one covariate
    for s in range(6):
        r=np.random.default_rng([61,6,s]); u=r.uniform([0,20][s%2],[1,30][s%2],300); yield f"powers {s}",np.column_stack([u**k for k in range(1,6)]),lives(r,np.column_stack([u-u.mean()]),np.array([.8 if s%2==0 else .08])),.3,r
def fits():
    for name,Z,x,share,r in cases():
        n=len(x); q=np.quantile(x,1-share); c=(x>q).astype(int); x=np.minimum(x,q); tl=np.where(r.random(n)<.5,x*r.uniform(0,.9,n),0.); lo=np.floor(x/15)*15
        for how in ("plain","late","ranges"):
            if n>5000 and how!="plain": continue
            for f in F:
                if n>5000 and f not in("WPH","LLPO","GPH","WAFT"): continue
                kw={"late":{"tl":tl}}.get(how,{}); X,C=(x,c) if how!="ranges" else (np.column_stack([lo,lo+15]),np.where(c==1,1,2))
                if how=="ranges": X[C==1]=np.where(True,X[C==1][:,:1],0)
                yield f"{name}|{how}|{f}",F[f],X,Z,C,kw
class Late(Exception): pass
def ring(*a): raise Late()
signal.signal(signal.SIGALRM,ring)
for k,(tag,f,X,Z,C,kw) in enumerate(fits()):
    if k%of!=part: continue
    if tag in DONE: continue
    t=time.time(); signal.alarm(90)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(X,Z=Z,c=C,**kw); out=[m.maximum,float(m.neg_ll()),[float(v) for v in m.params]]
        except Late: out=["LATE",None,None]
        except Exception as e: out=["!"+type(e).__name__,None,str(e)[:200]]
        finally: signal.alarm(0)
    print(json.dumps([tag,*out,sorted(str(a.message)[:300] for a in w),round(time.time()-t,2)]),flush=True)

"""Every kind of row x every kind of window x many families x many kinds of fit, one line each; widec.py puts two heads beside each other.
wide.py OUT PART OF (goes on where OUT stops)"""
import numpy as np,surpyval as sp,warnings,json,sys,os,signal,time
outn,part,of=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); INF=np.inf; no=0
seen={tuple(json.loads(l)[0]) for l in open(outn)} if os.path.exists(outn) else set(); out=open(outn,"a")
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late)
def ll(m):
    v=getattr(m,"_neg_ll",None); v=m.neg_ll if v is None else v; return -float(v() if callable(v) else v)
FAM={"Weibull":(1,lambda r,n:10*r.weibull(1.8,n)+.6,{"beta":1.5}),"Gamma":(1,lambda r,n:r.gamma(2.2,4,n)+.6,{"alpha":2.}),"Gompertz":(1,lambda r,n:np.minimum(np.log1p(.1*r.exponential(size=n)/.06)/.1,60.)+.6,{"shape":.05}),
     "InverseGaussian":(1,lambda r,n:r.wald(9,20,n)+.6,None),"LogLogistic":(1,lambda r,n:9*(1/r.uniform(.03,.97,n)-1)**.45+.6,{"beta":2.}),"ExpoWeibull":(1,lambda r,n:10*r.weibull(1.8,n)+.6,{"beta":1.5}),"LogNormal":(1,lambda r,n:np.exp(r.normal(2,.6,n))+.6,{"sigma":.6}),
     "Beta":(0,lambda r,n:np.clip(r.beta(2.2,3,n),.03,.93),{"alpha":2.}),"Poisson":(2,lambda r,n:r.poisson(6,n)+1.,None),"NegativeBinomial":(2,lambda r,n:r.negative_binomial(3,.35,n)+1.,None),"BetaGeometric":(2,lambda r,n:np.ceil(r.geometric(np.clip(r.beta(3,8,n),.02,.98)))+0.,None),"Geometric":(2,lambda r,n:r.geometric(.2,n)+0.,None)}
for s in map(int,os.environ['SEEDS'].split(',')):
  for fam,(kind,draw,held) in FAM.items():
    if fam not in os.environ["FAMS"].split(","): continue
    D=getattr(sp,fam); r=np.random.default_rng([9710,s,list(FAM).index(fam)]); n=24; life=draw(r,n); Z=r.normal(size=(n,1)); own=r.uniform(1.2,2.5,n); i=np.arange(n); cen=i%4==0
    if kind==0: life=np.round(life,4); lo,hi=np.maximum(life-.04,.005),life+.03; early=lambda f:np.round(f*lo,4); tl1=.004; right1=.99; R=1-(1-hi)*r.uniform(.1,.7,n); cl,cr=.8*life,np.minimum(1.05*life,.95)
    elif kind==1: lo,hi=np.maximum(np.floor(life)-1,.5),np.floor(life)+2.; early=lambda f:f*lo; tl1=.4; right1=1.2*(hi.max()+1); R=own*(hi+1); cl,cr=.8*life,1.1*life
    else: lo,hi=np.maximum(life-2,0),life+1; early=lambda f:np.zeros(n)+(life>2)*1.; tl1=0.; right1=hi.max()+4; R=np.ceil(own*(hi+1)); cl,cr=np.maximum(life-1,1),life+1
    if kind==2 and s==1: early=lambda f:np.zeros(n)
    C=lambda v:np.where(cen,v,0); u=i%4
    ROWS={"exact":(life,life,0*i),"running":(np.where(cen,cl,life),)*2+(C(1),),"found failed":(np.where(cen,cr,life),)*2+(C(-1),),"intervals":(lo,hi,0*i+2),"exact+intervals":(np.where(cen,lo,life),np.where(cen,hi,life),C(2)),
          "all kinds":(np.where(u==1,lo,life),np.where(u==1,hi,life),np.array([0,2,1,-1])[u]),"running+found":(life,life,np.where(cen,1,-1)),"tied":(np.where(i<n//2,life[0],life),)*2+(0*i,)}
    tlo=early(.1); some=np.where(cen,-INF,tlo); rsome=np.where(cen,INF,R)
    WIN={"none":(None,None),"left one":(tl1,None),"left own":(tlo,None),"left some":(some,None),"right one":(None,right1),"right own":(None,R),"right some":(None,rsome),"both":(tl1,right1),"both own":(tlo,R),"both some":(some,rsome)}
    for rn,(xl,xr,c) in ROWS.items():
        if rn not in ("running+found","tied","exact+intervals"): continue
        for wn,(tl,tr) in WIN.items():
            for k in ((1.,1e3) if kind==1 else (1.,)):
                c=np.asarray(c).astype(int); X=np.c_[xl,xr]*k if np.any(c==2) else xl*k; kw=dict(c=c)
                if tl is not None: kw["tl"]=np.asarray(tl)*k if np.ndim(tl) else tl*k
                if tr is not None: kw["tr"]=np.asarray(tr)*k if np.ndim(tr) else tr*k
                F={"plain":lambda:D.fit(X,**kw),"PH":lambda:sp.PH(D).fit(X,Z=Z,**kw)}
                if k==1:
                    F.update({"counts":lambda:D.fit(X,n=i%3+1,**kw),"lfp":lambda:D.fit(X,lfp=True,**kw),"MPS":lambda:D.fit(X,how="MPS",**kw)})
                    if held: F["held"]=lambda:D.fit(X,fixed=held,**kw)
                    if kind<2: F["Distributional"]=lambda:sp.Distributional(D).fit(X,Z,**kw)
                    if kind==1: F.update({"AFT":lambda:sp.AFT(D).fit(X,Z=Z,**kw),"PO":lambda:sp.PO(D).fit(X,Z=Z,**kw),"AH":lambda:sp.AH(D).fit(X,Z=Z,**kw),"frailty":lambda:sp.Frailty(D).fit(X,Z=Z,groups=i%6,**kw),"fr ln":lambda:sp.Frailty(D,frailty="lognormal").fit(X,Z=Z,groups=i%6,**kw),"fr ig":lambda:sp.Frailty(D,frailty="inverse_gaussian").fit(X,Z=Z,groups=i%6,**kw),"fr 3":lambda:sp.Frailty(D).fit(X,Z=Z,groups=i%3,**kw),"cure":lambda:sp.MixtureCure(D).fit(X,Z,**kw)})
                if kind==2: F['PH2']=lambda:sp.PH(D).fit(X,Z=np.c_[Z,i%2],n=i%2+1,**kw)
                for fn,f in F.items():
                    if fn not in os.environ['FNS'].split(','): continue
                    no+=1; key=(fam,s,rn,wn,k,fn)
                    if no%of!=part or key in seen: continue
                    t=time.time()
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        try:
                            signal.alarm(120); m=f(); signal.alarm(0); o=[ll(m),str(getattr(m,"maximum",None)),str(getattr(m,"maximum_exists",None)),np.ravel(np.asarray(m.params,float)).tolist()]
                        except Late: o=[None,"LATE","",None]
                        except Exception as e: signal.alarm(0); o=[None,"ERR "+type(e).__name__,str(e)[:300],None]
                    out.write(json.dumps([key,*o,[str(q.message)[:120] for q in w if not issubclass(q.category,(DeprecationWarning,))][:4],round(time.time()-t,2)])+"\n"); out.flush()
out.write('["done"]\n'); out.close()

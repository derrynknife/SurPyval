"""Every kind of row with every kind of window (and unit, and fit), one line each; rwc.py puts two heads beside each other.
rw.py OUT PART OF"""
import numpy as np,surpyval as sp,warnings,json,sys; warnings.simplefilter("ignore"); Gz=sp.Gompertz
out=open(sys.argv[1],"w"); part,of=int(sys.argv[2]),int(sys.argv[3]); INF=np.inf; no=0
def ll(m):
    v=getattr(m,"_neg_ll",None); v=m.neg_ll if v is None else v; return -float(v() if callable(v) else v)
for s in range(3):
    r=np.random.default_rng([9700,s]); n=24; a=[.1,-.02,.03][s]; life=np.minimum(np.log(np.maximum(1+a*r.exponential(size=n)/.06,1e-9))/a,60.)+3.2; Z=r.normal(size=(n,1)); own=r.uniform(1.2,2.5,n)
    lo,hi=np.maximum(np.floor(life)-1,.5),np.floor(life)+2.; cen=np.arange(n)%4==0; q=life.copy()
    ROWS={"exact":(life,life,0*life),"running":(np.where(cen,.8*life,life),)*2+(np.where(cen,1,0),),"found failed":(np.where(cen,1.1*life,life),)*2+(np.where(cen,-1,0),),"intervals":(lo,hi,np.full(n,2)),"exact+intervals":(np.where(cen,lo,life),np.where(cen,hi,life),np.where(cen,2,0)),
          "all kinds":(np.where(np.arange(n)%4==1,lo,life),np.where(np.arange(n)%4==1,hi,life),np.array([0,2,1,-1])[np.arange(n)%4]),"running+found":(life,life,np.where(cen,1,-1)),"zero":(np.where(np.arange(n)==0,0.,life),)*2+(0*life,)}
    top=hi.max()+1
    WIN={"none":(None,None),"left one":(.4,None),"left own":(.1*lo,None),"left some":(np.where(cen,-INF,.1*lo),None),"right one":(None,1.2*top),"right own":(None,own*(hi+1)),"right some":(None,np.where(cen,INF,own*(hi+1))),"both":(.4,1.2*top),"both own":(.1*lo,own*(hi+1)),"both some":(np.where(cen,-INF,.1*lo),np.where(cen,INF,own*(hi+1)))}
    for rn,(xl,xr,c) in ROWS.items():
        for wn,(tl,tr) in WIN.items():
            for k in (1.,1e-3,1e3):
                X=np.c_[xl,xr]*k if np.any(np.asarray(c)==2) else xl*k; kw=dict(c=np.asarray(c).astype(int))
                if tl is not None: kw["tl"]=np.asarray(tl)*k if np.ndim(tl) else tl*k
                if tr is not None: kw["tr"]=np.asarray(tr)*k if np.ndim(tr) else tr*k
                F={"plain":lambda:Gz.fit(X,**kw),"counts":lambda:Gz.fit(X,n=np.arange(n)%3+1,**kw),"lfp":lambda:Gz.fit(X,lfp=True,**kw),"MPS":lambda:Gz.fit(X,how="MPS",**kw),"rate held":lambda:Gz.fit(X,fixed={"rate":.05/k},**kw),
                   "PH":lambda:sp.PH(Gz).fit(X,Z=Z,**kw),"AFT":lambda:sp.AFT(Gz).fit(X,Z=Z,**kw),"PO":lambda:sp.PO(Gz).fit(X,Z=Z,**kw),"AH":lambda:sp.AH(Gz).fit(X,Z=Z,**kw),"penalised":lambda:sp.Frailty(Gz).fit(X,Z=Z,groups=np.arange(n)%6,penalizer=.1,**kw)}
                for fn,f in F.items():
                    no+=1
                    if no%of!=part or (k!=1. and fn not in("plain","PH")): continue
                    try: m=f(); o=[ll(m),str(m.maximum),np.ravel(np.asarray(m.params,float)).tolist()]
                    except Exception as e: o=[None,"ERR "+type(e).__name__+" "+str(e)[:90],None]
                    out.write(json.dumps([[s,rn,wn,k,fn],*o])+"\n"); out.flush()
out.write('"done"\n')

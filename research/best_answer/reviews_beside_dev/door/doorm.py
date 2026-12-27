"""Which fits go to the direct solver: all doors, one line each. door.py OUT PART OF"""
import numpy as np,surpyval as sp,warnings,json,sys,signal,copy,itertools,pickle
import pandas as pd
HOW=sys.argv[4]
out=open(sys.argv[1],"w"); part,of=int(sys.argv[2]),int(sys.argv[3]); INF=np.inf; no=0
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late)
def J(v):
    try: return np.asarray(v,float).ravel().tolist()
    except Exception: return str(v)[:80]
def crit(m):
    x,c,n=(m.data[k] for k in "xcn")
    if HOW=="MPS":
        s0,s1=m.dist.support; tl,tr=getattr(m,"tl",-INF),getattr(m,"tr",INF); g=float(getattr(m,"gamma",0) or 0)
        tl=-INF if tl is None or np.size(tl)>1 or not float(tl)>s0 else float(tl)-g; tr=INF if tr is None or np.size(tr)>1 or not float(tr)<s1 else float(tr)-g
        with np.errstate(all="ignore"): return float(np.sum(n))*float(m.dist.neg_mean_D(x-g,c,n,tl,tr,*m.params))
    X=np.repeat(x,np.asarray(n,int)); 
    with np.errstate(all="ignore"): return float(abs(m.mean()-X.mean())/X.std()+abs(m.var()/X.var()-1))
class P:
    """A family that is fitted by HOW."""
    def __init__(s,d): s.__dict__["d"]=d
    def __getattr__(s,k): return getattr(s.d,k)
    def fit(s,*a,**k): k.setdefault("how",HOW); return s.d.fit(*a,**k)
    def fit_from_df(s,*a,**k): return s.d.fit_from_df(*a,how=HOW,**k)
    def fit_from_fsli(s,*a,**k): return s.d.fit_from_fsli(*a,how=HOW,**k)
def tell(m,deep):
    o=dict(params=J(m.params),neg_ll=crit(m),nll=float(m.neg_ll()),gap=J(getattr(m,"maximum_gap",None) or -1),maximum=str(m.maximum),exists=str(getattr(m,"maximum_exists",None)),opt=str(getattr(m,"optimizer",None)),gamma=J(getattr(m,"gamma",0)),p=J(getattr(m,"p",1)),f0=J(getattr(m,"f0",0)))
    res=getattr(m,"res",None); o["res"]=sorted(res.keys()) if res is not None else None; o["attr"]=sorted(k for k in vars(m)); 
    F={"aic":lambda:m.aic(),"aicc":lambda:m.aic_c(),"bic":lambda:m.bic(),"se":lambda:list(m.standard_errors().values()) if isinstance(m.standard_errors(),dict) else m.standard_errors(),"hess_inv":lambda:m.hess_inv,"cov":lambda:m.covariance()}
    if deep:
        q=float(np.ravel(m.qf(.4))[0]); F.update({"sf":lambda:m.sf([q]),"cb":lambda:m.cb([q]),"cb hf":lambda:m.cb([q],on="hf"),"lr":lambda:m.cb([q],method="lr"),"pcb0":lambda:m.param_cb(m.dist.parameter_names[0]),"pcb1":lambda:m.param_cb(m.dist.parameter_names[-1]),"plr1":lambda:m.param_cb(m.dist.parameter_names[-1],method="lr"),"qcb":lambda:m.quantile_cb(.1),"mean":lambda:m.mean(),"dict":lambda:sp.from_dict(json.loads(json.dumps(m.to_dict()))).cb([q]),"pickle":lambda:pickle.loads(pickle.dumps(m)).params,"repr":lambda:len(repr(m)),"resid":lambda:m.dist.fit_from_df is not None})
    for k,f in F.items():
        try: o[k]=J(f())
        except Exception as e: o[k]="ERR "+type(e).__name__+" "+str(e)[:80]
    return o
def rec(key,f,deep=False):
    global no
    no+=1
    if no%of!=part: return
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: signal.alarm(60); m=f(); fitw=sorted({q.category.__name__+": "+str(q.message)[:140] for q in w if not issubclass(q.category,DeprecationWarning)}); o=tell(m,deep); signal.alarm(0)
        except Late: o,fitw="LATE",[]
        except Exception as e: signal.alarm(0); o,fitw="ERR "+type(e).__name__+" "+str(e)[:200],[]
    out.write(json.dumps([key,o,fitw])+"\n"); out.flush()
LAWS={"Weibull":1,"LogNormal":1,"LogLogistic":1,"Normal":1,"Logistic":1,"Gumbel":1,"GumbelLEV":-1,"Gamma":1} if HOW=="MPS" else {"Weibull":1,"LogLogistic":1,"LogNormal":1,"Gamma":1}
def ages(law,r,n):
    x=10*r.weibull(1.6,n)+.3
    return np.log(x) if law in("Gumbel","Normal","Logistic") else -np.log(x) if law=="GumbelLEV" else x
for law,oc in LAWS.items():
    D=P(getattr(sp,law)); real=law in("Gumbel","GumbelLEV","Normal","Logistic")
    for s in range(2):
        r=np.random.default_rng([9900,s,len(law)]); n=[18,7][s]; x=ages(law,r,n); i=np.arange(n); cen=i%3==0; wd=.2*np.ptp(x)
        lo,hi=x-wd*.3,x+wd*.3
        if not real: lo=np.maximum(lo,.1*x)
        ROWS={"exact":(x,x,0*i),"running":(x,x,np.where(cen,1,0)),"found":(x,x,np.where(cen,-1,0)),"intervals":(lo,hi,0*i+2),"mixed int":(np.where(cen,lo,x),np.where(cen,hi,x),np.where(cen,2,0)),"both kinds":(x,x,np.where(cen,1,np.where(i%3==1,-1,0))),"tied":(np.where(i<n//2,x[1],x),)*2+(np.where(i%4==3,oc,0),),"zero width":(x,x,0*i)}
        low=x.min()-wd if real else .5*x.min(); top=x.max()+2*wd
        WIN={"none":{}, "tl one":dict(tl=low),"tl own":dict(tl=lo-wd if real else .5*lo),"tl some":dict(tl=np.where(cen,lo-wd if real else .5*lo,-INF)),"tl 0":dict(tl=0. if not real else -INF),"tr one":dict(tr=top),"tr own":dict(tr=hi+wd),"tr some":dict(tr=np.where(cen,hi+wd,INF)),"both":dict(tl=low,tr=top)}
        WT={"":{}, "n":dict(n=i%3+1),"n big":dict(n=np.where(i%5==0,10**6,1)),"n 0":dict(n=np.where(i%5==4,0,2)),"w frac":dict(w=np.linspace(.2,1.7,n)),"w 1e6":dict(w=np.where(i%5==0,1e6,1.)),"w 0":dict(w=np.where(i%5==4,0.,1.)),"w ones":dict(w=np.ones(n)),"n w":dict(n=i%2+1,w=np.linspace(.5,1.5,n))}
        for (rn,(a,b,c)),(wn,w),(tn,wt) in itertools.product(ROWS.items(),WIN.items(),WT.items()):
            if (s==1 and tn not in("","n 0")) or tn[:1]=="w" or tn=="n w": continue
            X=np.c_[a,b] if np.any(c==2) or rn=="zero width" else a
            rec([law,s,"rows",rn,wn,tn],lambda:D.fit(X,c=c,**w,**wt),deep=tn in("","n","w frac") and wn in("none","tl own","tr own") )
        c=np.where(cen,oc,0); f=x[c==0]; k=x[c!=0]; side="r" if oc==1 else "l"
        FM={"list":lambda:D.fit(x.tolist(),c=c.tolist()),"xl xr":lambda:D.fit(xl=np.where(c==0,x,x if oc==1 else -INF),xr=np.where(c==0,x,INF if oc==1 else x)),"fsli":lambda:D.fit_from_fsli(f=f,**({"s":k} if oc==1 else {"l":k})),"ff":lambda:D.fit_from_ffsn if 0 else D.fit_from_df(pd.DataFrame(dict(x=x,c=c)),x="x",c="c"),"df tl":lambda:D.fit_from_df(pd.DataFrame(dict(x=x,c=c,a=x-3*wd if real else .3*x,n=i%2+1)),x="x",c="c",tl="a",n="n"),"data":lambda:D.fit(sp.SurpyvalData(x,c=c)),"unsorted data":lambda:D.fit(sp.SurpyvalData(x,c=c,group_and_sort=False)),"ints":lambda:D.fit(np.round(3*x).astype(int),c=c),"float32":lambda:D.fit(x.astype("float32"),c=c),"object":lambda:D.fit(x.astype(object),c=c),"series":lambda:D.fit(pd.Series(x,index=i[::-1]),c=pd.Series(c)),"tuple":lambda:D.fit(tuple(x))}
        for fn,g in FM.items(): rec([law,s,"form",fn],g,True)
        pn=D.parameter_names; p0=np.array([float("%.2g"%v) for v in D.fit(x).params])
        OP={**{f"fixed {q}":(lambda q=q,v=v:D.fit(x,c=c,fixed={q:float(v)})) for q,v in zip(pn,p0)},"init":lambda:D.fit(x,c=c,init=[float(v)*1.3 for v in p0]),"init far":lambda:D.fit(x,c=c,init=[float(p0[0])*30,float(p0[1])*20]),"lfp":lambda:D.fit(x,c=c,lfp=True),"offset":lambda:D.fit(x,c=c,offset=True),"zi":lambda:D.fit(np.r_[0,0,x],c=np.r_[0,0,c],zi=True),"zi n":lambda:D.fit(np.r_[0,x],c=np.r_[0,c],n=np.r_[4,i%2+1],zi=True),"zi late":lambda:D.fit(np.r_[0,0,x],c=np.r_[0,0,c],tl=np.r_[-INF,-INF,.4*x],zi=True),"zi no zeros":lambda:D.fit(x,c=c,zi=True),"zi lfp":lambda:D.fit(np.r_[0,x],c=np.r_[0,c],zi=True,lfp=True),"zi w":lambda:D.fit(np.r_[0,x],c=np.r_[0,c],w=np.r_[2.5,np.linspace(.5,1.5,n)],zi=True),"zeros":lambda:D.fit(np.r_[0,x],c=np.r_[0,c]),"running at 0":lambda:D.fit(np.r_[0,x],c=np.r_[1,c]),**{h:(lambda h=h:D.fit(x,c=c,how=h)) for h in ("MLE","MPP")},"exact":lambda:D.fit(x),"exact lfp":lambda:D.fit(x,lfp=True),"exact zi":lambda:D.fit(np.r_[0,x],zi=True),"exact offset":lambda:D.fit(x,offset=True),**{f"exact fixed {q}":(lambda q=q,v=v:D.fit(x,fixed={q:float(v)})) for q,v in zip(pn,p0)}}
        for on,g in OP.items(): rec([law,s,"option",on],g,True)
        for k in (1e-300,1e-100,1e-9,1e-3,1e3,1e9,1e100,1e300): rec([law,s,"unit",k],lambda:D.fit(x*k,c=c),True); rec([law,s,"unit exact",k],lambda:D.fit(x*k),True); rec([law,s,"unit late",k],lambda:D.fit(x*k,c=c,tl=(x-3*wd if real else .3*x)*k))
        for e in (1e-3,1e-6,1e-9,1e-12,1e-15): rec([law,s,"near",e],lambda:D.fit(5*(1+e*x),c=c),True); rec([law,s,"near exact",e],lambda:D.fit(5*(1+e*x)))
        for sh in (1e2,1e5,1e8,1e12): rec([law,s,"shifted",sh],lambda:D.fit(x+sh,c=c))
        FEW={"one failure":([x[1]],[0]),"one, running after":([x[1],x.max()+1],[0,oc]),"one, running before":([x[1],x[1]-.5*(1 if real else x[1])],[0,oc]),"two":(x[:2],[0,0]),"two tied":([x[1]]*2,[0,0]),"two tied, one runs on":([x[1]]*2+[x.max()+1],[0,0,oc]),"two, all else running":(x,np.where(i<2,0,oc)),"no failure":(x,0*i+oc),"nan":(np.r_[x,np.nan],None),"inf":(np.r_[x,INF],np.r_[c,oc]),"negative":(np.r_[x,-1.],None),"empty":([],None),"many tied":(np.r_[np.full(50,x[1]),x],None)}
        for fn,(a,cc) in FEW.items(): rec([law,s,"few",fn],lambda:D.fit(a,c=cc),fn[:3] in("two","one"))
        D0,D=D,D.d
        class Same(type(D)): pass
        def ch(D=D):
            o=copy.copy(D); H=D.Hf; h=D.hf; g=.02
            import autograd.numpy as a_
            o.Hf=lambda x,*p:H(x,*p)+g*x; o.hf=lambda x,*p:h(x,*p)+g; o.sf=lambda x,*p:a_.exp(-o.Hf(x,*p)); o.ff=lambda x,*p:-a_.expm1(-o.Hf(x,*p)); o.df=lambda x,*p:o.hf(x,*p)*o.sf(x,*p); o.log_sf=lambda x,*p:-o.Hf(x,*p); o.log_ff=lambda x,*p:a_.log(o.ff(x,*p)); o.log_df=lambda x,*p:a_.log(o.hf(x,*p))-o.Hf(x,*p); return o
        class Ch(type(D)):
            def Hf(s_,x,*p): return D.Hf(x,*p)*1.5
            def log_sf(s_,x,*p): return -1.5*D.Hf(x,*p)
            def log_df(s_,x,*p): return D.log_hf(x,*p)+np.log(1.5)-1.5*D.Hf(x,*p) if hasattr(D,"log_hf") else np.log(1.5*D.hf(x,*p))-1.5*D.Hf(x,*p)
        def nb(at):
            o=copy.copy(D); b=list(o.bounds); v=float(p0[at]); b[at]=((b[at][0],v-.1*abs(v))); o.bounds=tuple(b); return o
        rec([law,s,"law","same class"],lambda:P(Same("Mine")).fit(x),True)
        if not real: rec([law,s,"law","changed object"],lambda:P(ch()).fit(x))
        rec([law,s,"law","changed class"],lambda:P(Ch("Mine")).fit(x)); rec([law,s,"law","narrow 0"],lambda:P(nb(0)).fit(x)); rec([law,s,"law","narrow 1"],lambda:P(nb(1)).fit(x))
        def ff(which):
            import autograd.numpy as a_
            o=copy.copy(D); f=getattr(D,which); setattr(o,which,(lambda *p:f(*p)**1.3) if which!="moment" else (lambda n_,*p:1.1**n_*f(n_,*p))); return o
        for q in ("ff","df","moment"): rec([law,s,"law","replaced "+q],lambda q=q:P(ff(q)).fit(x))
        rec([law,s,"boot"],lambda:D0.fit(x)); 
        def bt():
            m=D0.fit(x); b=m.bootstrap(6,random_state=1); m.params=np.r_[m.params,b.params.ravel()][:2]; print(json.dumps([law,s,[q.method for q in b.models][:2],b.params.round(6).tolist(),b.unverified,b.failed]),flush=True); return m
        rec([law,s,"boot","6"],bt)
        D=D0
out.write('"done"\n')

"""Fits with a limited share: every kind of row x every kind of window x weights or none, many families; one line each.
share.py OUT PART OF   (env SEEDS, FAMS). cmp.py puts two versions beside each other."""
import numpy as np,surpyval as sp,warnings,json,sys,os,signal,time
from step import step
outn,part,of=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); INF=np.inf; no=0
seen={tuple(json.loads(l)[0]) for l in open(outn)} if os.path.exists(outn) else set(); out=open(outn,"a")
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late)
ALL="Weibull Gamma Gompertz InverseGaussian LogLogistic LogNormal ExpoWeibull Exponential Normal Gumbel Logistic Beta".split()
for s in map(int,os.environ["SEEDS"].split(",")):
  for fam in os.environ.get("FAMS",",".join(ALL)).split(","):
    D=getattr(sp,fam); r=np.random.default_rng([9750,s,ALL.index(fam)]); n=[24,12,7,40][s%4]; i=np.arange(n)
    p=[.75,.6,.9][s%3]; life=np.round([10*r.weibull(1.8,n)+.6,r.gamma(6,1.5,n)+.6,np.exp(r.normal(2,.8,n))+.3][s%3],[1,0,1][s%3])+(.5 if s%3==1 else 0)
    never=r.random(n)>p; look=np.round(np.where(never,life.max()*r.uniform(.7,1.6,n),life*r.uniform(1.,1.5,n)),1)+.1; run0=np.round(life*r.uniform(.4,.95,n),1)+.1; life=life+.1
    u=r.integers(0,4,n); cen=u==0; f=100. if fam=="Beta" else 1.; W=np.round(r.uniform(.2,3,n),2); N=r.integers(1,9,n); own=r.uniform(1.3,2.5,n)
    if fam=="Beta": f=1/(1.05*max(look.max(),life.max()+2)*2.6)
    lo,hi=np.maximum(np.floor(life)-1,.05),np.floor(life)+2.
    x0=np.where(never,look,life); c0=never*1
    ROWS={"exact+never":(x0,x0,c0),"status":(np.where(never|(u==1),np.where(never,look,run0),look),)*2+(np.where(never|(u==1),1,-1),),
          "intervals+never":(np.where(never,look,lo),np.where(never,look,hi),np.where(never,1,2)),"exact+found+never":(np.where(never,look,np.where(cen,look,life)),)*2+(np.where(never,1,np.where(cen,-1,0)),),
          "all kinds":(np.where(never,look,np.where(u==1,lo,np.where(cen,look,life))),np.where(never,look,np.where(u==1,hi,np.where(cen,look,life))),np.where(never,1,np.where(u==1,2,np.where(cen,-1,0)))),
          "found+intervals+never":(np.where(never,look,np.where(cen,look,lo)),np.where(never,look,np.where(cen,look,hi)),np.where(never,1,np.where(cen,-1,2))),
          "one age":(np.where(never,look,life[0]),)*2+(c0,), "inspected":(np.where(never,12.1,np.where(u<2,6.1,9.1)),)*2+(np.where(never|(u==1),1,-1),)}
    for rn,(xl,xr,c) in ROWS.items():
        top=max(xr.max(),xl.max()); first=np.minimum(xl,xr)
        WIN={"none":(None,None),"left one":(.04,None),"left own":(np.round(.3*first,2),None),"left some":(np.where(u>1,-INF,np.round(.3*first,2)),None),"right one":(None,1.2*top),"right own":(None,own*(xr+1)),"right some":(None,np.where(c==1,INF,own*(xr+1))),
             "both":(.04,1.2*top),"both some":(np.where(u>1,-INF,.3*first),np.where((c==1)|(u==2),INF,own*(xr+1)))}
        for wn,(tl,tr) in WIN.items():
            for wt in ("","n","w"):
                no+=1; key=(fam,s,rn,wn,wt)
                if no%of!=part or key in seen: continue
                if os.environ.get('ROWS') and rn not in os.environ['ROWS'].split(','): continue
                kw=dict(c=c.astype(int),lfp=True); X=(np.c_[xl,xr] if np.any(c==2) else xl)*f
                if tl is not None: kw["tl"]=np.asarray(tl)*f if np.ndim(tl) else tl*f
                if tr is not None: kw["tr"]=np.asarray(tr)*f if np.ndim(tr) else tr*f
                if wt: kw[wt]=N if wt=="n" else W
                ww={"":np.ones(n),"n":N*1.,"w":W}[wt]
                st=None if np.any(c==0) else step(xl*f,xr*f,c,np.broadcast_to(-INF if tl is None else kw["tl"],n),np.broadcast_to(INF if tr is None else kw["tr"],n),ww)
                t=time.time()
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    try:
                        signal.alarm(120); m=D.fit(X,**kw); signal.alarm(0); o=[-float(m._neg_ll),str(m.maximum),"",[*map(float,m.params),float(m.lfp_p)]]
                    except Late: o=[None,"LATE","",None]
                    except Exception as e: signal.alarm(0); o=[None,"ERR "+type(e).__name__,str(e)[:300],None]
                out.write(json.dumps([key,*o,[str(q.message)[:170] for q in w if not issubclass(q.category,DeprecationWarning)][:4],round(time.time()-t,2),st])+"\n"); out.flush()
out.write('["done"]\n'); out.close()

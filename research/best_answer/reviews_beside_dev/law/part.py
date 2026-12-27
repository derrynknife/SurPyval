"""A law with some of its nine functions written beside the same law with all nine: every kind of row and window. part.py PART OF"""
import sys,warnings,numpy as np,autograd.numpy as anp,surpyval as sp,collections,signal,copy
warnings.simplefilter("ignore"); part,of=int(sys.argv[1]),int(sys.argv[2]); INF=np.inf
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late)
f=.03
def funcs(B,disc):
    if disc:   # a count: the family's, thinned by a chance of 0.05 at each count
        g=-np.log(.95); lo=1 if B is sp.Geometric else 0
        H=lambda x,*p:B.Hf(x,*p)+g*(anp.maximum(x-lo+1.,0.)); S=lambda x,*p:anp.exp(-H(x,*p))
        h=lambda x,*p:1-(1-B.hf(x,*p))*.95
        lb=lambda x,*p:anp.where(x-1<lo,0.,H(anp.where(x-1<lo,x,x-1.),*p))
        d=lambda x,*p:h(x,*p)*anp.exp(-lb(x,*p)); ld=lambda x,*p:anp.log(h(x,*p))-lb(x,*p)
    else:
        H=lambda x,*p:B.Hf(x,*p)+f*x; h=lambda x,*p:B.hf(x,*p)+f; S=lambda x,*p:anp.exp(-H(x,*p)); d=lambda x,*p:h(x,*p)*S(x,*p); ld=lambda x,*p:anp.log(h(x,*p))-H(x,*p)
    return dict(Hf=H,hf=h,sf=S,ff=lambda x,*p:-anp.expm1(-H(x,*p)),df=d,log_sf=lambda x,*p:-H(x,*p),log_ff=lambda x,*p:anp.log(-anp.expm1(-H(x,*p))),log_hf=lambda x,*p:anp.log(h(x,*p)),log_df=ld)
def law(B,names,F,way):
    if way=="object":
        o=copy.copy(B); [setattr(o,k,F[k]) for k in names]; return o
    return type("L",(type(B),),{k:(lambda v:lambda s,x,*p:v(x,*p))(F[k]) for k in names})("Mine")
WAYS={"Hf":("Hf",),"sf":("sf",),"ff":("ff",),"log_sf":("log_sf",),"Hf hf":("Hf","hf"),"sf df":("sf","df"),"five":("Hf","hf","sf","ff","df"),"logs":("log_sf","log_ff","log_df")}
no=0; C=collections.Counter(); bad=[]
for s,(fam,disc) in enumerate((("Weibull",0),("Gamma",0),("LogNormal",0),("Gompertz",0),("NegativeBinomial",1),("Geometric",1))):
    B=getattr(sp,fam); F=funcs(B,disc); r=np.random.default_rng([9720,s]); n=30; life=r.geometric(.15,n)+0. if disc else 9*r.weibull(1.7,n)+.3
    i=np.arange(n); cen=i%4==0; Z=r.normal(size=(n,1)); own=r.uniform(1.3,2.5,n)
    lo,hi=(np.maximum(life-1,0),life+2) if disc else (.8*life,1.2*life); u=i%4
    ROWS={"exact":(life,life,0*i),"running":(life,life,np.where(cen,1,0)),"intervals":(lo,hi,0*i+2),"all kinds":(np.where(u==1,lo,life),np.where(u==1,hi,life),np.array([0,2,1,-1])[u])}
    tl=np.where(life>2,1.,0.) if disc else .1*lo; tr=np.ceil(own*(hi+1))
    WIN={"none":{}, "left":dict(tl=tl),"right":dict(tr=tr),"both":dict(tl=tl,tr=tr)}
    for rn,(a,b,c) in ROWS.items():
        X=np.c_[a,b] if np.any(c==2) else a
        for wn,w in WIN.items():
            kw=dict(c=c,**w)
            FIT={"plain":lambda D:D.fit(X,**kw),"counts":lambda D:D.fit(X,n=i%3+1,**kw),"lfp":lambda D:D.fit(X,lfp=True,**kw),"PH":lambda D:sp.PH(D).fit(X,Z=Z,**kw)}
            if not disc: FIT.update({"AFT":lambda D:sp.AFT(D).fit(X,Z=Z,**kw),"PO":lambda D:sp.PO(D).fit(X,Z=Z,**kw),"AH":lambda D:sp.AH(D).fit(X,Z=Z,**kw),"Distributional":lambda D:sp.Distributional(D).fit(X,Z,**kw),"offset":lambda D:D.fit(X,offset=True,**kw),"MPS":lambda D:D.fit(X,how="MPS",**kw)})
            if wn!="right" and wn!="both" and not disc: FIT["frailty"]=lambda D:sp.Frailty(D).fit(X,Z=Z,groups=i%6,**kw)
            for fn,ft in FIT.items():
                no+=1
                if no%of!=part: continue
                def go(D):
                    try: signal.alarm(60); m=ft(D); signal.alarm(0); return float(m.neg_ll()),str(m.maximum),np.ravel(m.params)
                    except Late: return None,"LATE",None
                    except Exception as e: signal.alarm(0); return None,type(e).__name__+" "+str(e)[:110],None
                full=go(law(B,tuple(F),F,"class")); ours=go(B)
                for nm,names in WAYS.items():
                    for way in (("class","object") if nm in("Hf","five") else ("class",)):
                        g=go(law(B,names,F,way))
                        if full[0] is None or g[0] is None: k="both refused" if full[0] is None and g[0] is None else "REFUSED, nine fitted" if g[0] is None else "fitted, nine refused"
                        else:
                            d=g[0]-full[0]; k="right" if abs(d)<1e-4 else "LOWER" if d>0 else "higher"
                            if k!="right" and ours[0] is not None and abs(g[0]-ours[0])<1e-6: k="THE FAMILY'S"
                        C[k]+=1
                        if k not in("right","both refused"): bad.append((k,fam,rn,wn,fn,nm,way,"nine",full[:2],"this",g[:2]))
    print(part,fam,dict(C),flush=True)
for b in sorted(bad,key=str): print(*b)

"""Processes; an unchanged subclass bit for bit; the package's own classes; import time is outside."""
from shift import *; import time; from surpyval.recurrent import *
out=lambda *a: print(*a,flush=True)
G=[3.,9.,20.,35.,56.,60.]; Cc=[0,0,0,0,0,1]; XR=np.concatenate([np.sort(np.round(np.random.default_rng(k).random(7)**.8*60,1)).tolist()+[60.] for k in range(6)]); I=np.repeat(np.arange(6),8); CC=np.tile([0]*7+[1],6); ZZ=np.where(I%2,1.,-1.)[:,None]; EE=np.where(CC==1,None,np.where(np.arange(48)%2,"a","b")).astype(object)
def proc(P,g,only=("cif","iif","log_iif"),nm="Mine"):
    b=type(P); d={n:(lambda f: lambda self,x,*p: f(x,*g(*p)))(getattr(P,n)) for n in only if hasattr(P,n)}; C_=type(nm,(b,),d); C_.__module__="users"; return C_()
for lab,P,g,sh in (("HPP",HPP,lambda r:(r+.02,),lambda p:p-np.r_[.02]),("CrowAMSAA",CrowAMSAA,lambda a,b:(a*2,b),lambda p:p/np.r_[2,1]),("Duane",Duane,lambda a,b:(a,b*2),lambda p:p/np.r_[1,2]),("CoxLewis",CoxLewis,lambda a,b:(a+1,b),lambda p:p-np.r_[1,0]),("GoelOkumoto",GoelOkumoto,lambda a,b:(a*2,b),lambda p:p/np.r_[2,1]),("MusaOkumoto",MusaOkumoto,lambda a,b:(a*2,b),lambda p:p/np.r_[2,1])):
  for nm in ("Mine",type(P).__name__):
    D=proc(P,g,nm=nm)
    U={"fit":lambda q:q.fit(XR,I,CC),"one item":lambda q:q.fit(G,c=Cc),"late":lambda q:q.fit(XR,I,CC,tl=np.full(48,.05)),"how MSE":lambda q:q.fit(XR,I,CC,how="MSE"),"frailty":lambda q:q.fit(XR,I,CC,frailty="gamma"),"PI":lambda q:ProportionalIntensityNHPP.fit(XR,ZZ,I,CC,baseline=q),"ARI":lambda q:ARI.fit(XR,I,CC,baseline=q),"cause":lambda q:CauseSpecificNHPP.fit(XR,I,CC,e=EE,dist=q),"CSPI":lambda q:CauseSpecificProportionalIntensity.fit(XR,ZZ,I,CC,e=EE,baseline=q),"changepoint":lambda q:ChangePoint(q).fit(np.r_[np.sort(XR[CC==0])[::2]+np.arange(21)*.01,61],c=[0]*21+[1]),"csf":lambda q:CauseSpecificFrailty.fit(XR,ZZ,I,CC,e=EE,baseline=q)}
    for u,f in U.items():
        try: a=f(P)
        except Exception as e: a=None; ea=str(e)[:80]
        try: b=f(D)
        except Exception as e: b=None; eb=type(e).__name__+" "+str(e)[:110]
        if a is None and b is None: continue
        if a is None or b is None: out(lab,nm,u,"ONE REFUSES family",ea if a is None else "fits","| mine",eb if b is None else "fits"); continue
        ll=lambda m:-float(m.neg_ll()) if callable(getattr(m,"neg_ll",None)) else -float(m._neg_ll) if hasattr(m,"_neg_ll") else float(getattr(m,"log_likelihood",0))
        try: d=ll(a)-ll(b)
        except Exception as e: d=str(e)[:50]
        bad=[]
        if u!="how MSE" and (isinstance(d,str) or abs(d)>1e-4): bad.append(("ll",d))
        if getattr(b,"maximum","")=="verified": bad.append("VERIFIED")
        t=[10.,30.]
        for q,h in {"cif":lambda m:m.cif(t),"iif":lambda m:m.iif(t),"cif_cb":lambda m:m.cif_cb(t),"inv":lambda m:m.inv_cif([1.,3.]) if hasattr(m,"inv_cif") else 0,"mtbf":lambda m:m.mtbf(t) if hasattr(m,"mtbf") else 0,"next":lambda m:m.time_to_next_failure(60.) if hasattr(m,"time_to_next_failure") else 0,"exact":lambda m:m.iif_cb(t,method="exact")}.items():
            if u not in("fit","one item","how MSE"): continue
            y,v=val(lambda:h(a)),val(lambda:h(b))
            if isinstance(v,str): continue
            if isinstance(y,str) or not np.allclose(y,v,rtol=2e-2,atol=1e-3,equal_nan=True): bad.append((q,y if isinstance(y,str) else y.tolist(),v.tolist()))
        if bad: out(lab,nm,u,getattr(b,"maximum",None),str(bad)[:300])
out("== unchanged subclasses, bit for bit")
for name in F:
    fam=getattr(sp,name); s=same(name); t0=time.perf_counter()
    for kw in (dict(x=X),dict(x=X,c=C),dict(x=X,c=C,tl=X*.3)):
        try: a=fam.fit(**kw)
        except Exception: continue
        b=s.fit(**kw)
        if a.params.tolist()!=b.params.tolist() or a.maximum!=b.maximum or a.optimizer!=b.optimizer: out(name,list(kw),a.params,b.params,a.maximum,b.maximum)
for P in (HPP,CrowAMSAA,Duane,CoxLewis):
    Q=type("Q",(type(P),),{"n":1})(); a,b=P.fit(XR,I,CC),Q.fit(XR,I,CC); out(type(P).__name__,a.params.tolist()==b.params.tolist(),a.maximum,b.maximum)

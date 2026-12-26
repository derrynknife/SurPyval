from shift import *
FITS={"exact":dict(x=X),"cens":dict(x=X,c=C),"late":dict(x=X,c=C,tl=X*.3),"window":dict(x=X,tl=X*.3,tr=X*2),"ranges":dict(x=np.c_[np.floor(X),np.floor(X)+1],c=np.full(24,2)),"offset":dict(x=X,offset=True),"lfp":dict(x=X,c=C,lfp=True),"MOM":dict(x=X,how="MOM"),"MPS":dict(x=X,how="MPS"),"MSE":dict(x=X,how="MSE"),"zi":dict(x=np.r_[X,0,0],zi=True)}
for name in (sys.argv[1:] or F):
    g,inv=F[name]; fam=getattr(sp,name); mine=shifted(name,g)
    for k,kw in FITS.items():
        a=b=None; ea=eb=""
        try: a=fam.fit(**kw)
        except Exception as e: ea=str(e)[:80]
        try: b=mine.fit(**kw)
        except Exception as e: eb=str(e)[:110]
        if a is None and b is None: continue
        if a is None or b is None: print(name,k,"ONE REFUSES: family",ea or a.params.round(4),"| mine",eb or b.params.round(4)); continue
        la=-a.neg_ll() if k not in("MOM","MPS","MSE") else 0; lb=-b.neg_ll() if la else 0
        want=inv(np.asarray(a.params,float)); got=np.asarray(b.params,float); bad=[]
        if abs(la-lb)>1e-5 or not np.allclose(want,got,rtol=2e-3,atol=2e-3): bad.append(f"params want {want.round(4)} got {got.round(4)} ll {la:.5f} {lb:.5f}")
        if b.maximum=="verified": bad.append("VERIFIED")
        t=np.array([4.,9.,15.])
        for m,f in {"sf":lambda q:q.sf(t),"hf":lambda q:q.hf(t),"cs":lambda q:q.cs(3.,5.),"sf_cb":lambda q:q.cb(t,on="sf"),"sf_lr":lambda q:q.cb(t,on="sf",method="lr"),"mean":lambda q:q.mean(),"var":lambda q:q.var(),"qf":lambda q:q.qf([.1,.5]),"mrl":lambda q:q.mrl(5.),"median":lambda q:q.qf(.5),"aic":lambda q:q.aic(),"entropy":lambda q:q.entropy()}.items():
            if m in("sf_cb","sf_lr") and k not in("exact","cens"): continue
            u,v=val(lambda:f(a)),val(lambda:f(b))
            if isinstance(u,str) and isinstance(v,str): continue
            if isinstance(u,str)!=isinstance(v,str) or u.shape!=v.shape or not np.allclose(u,v,rtol=5e-3,atol=2e-3,equal_nan=True): bad.append(f"{m}: {u} | {v}")
        if bad and k=="exact" or bad and any("params" in q or "VERI" in q for q in bad): print(name,k,b.maximum,"\n    "+"\n    ".join(x[:210] for x in bad))

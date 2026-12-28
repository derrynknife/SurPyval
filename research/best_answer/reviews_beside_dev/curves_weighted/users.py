"""What rests on the weighted curves, digits for a comparison of trees; extreme weights; unweighted fits."""
import json,warnings,time,numpy as np,surpyval as sp; print(sp.__file__[:22])
def say(l,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: v=f(); v=np.round(np.asarray(v,float),9).tolist() if not isinstance(v,str) else v
        except Exception as e: v=type(e).__name__+" "+str(e)[:120]
    print(l,"|",v,"|",sorted({q.category.__name__+":"+str(q.message)[:70] for q in W}),flush=True)
r=np.random.default_rng([281228,42]); x=r.weibull(1.5,12)*10; c=(r.uniform(size=12)<.2)*1; c[np.argmax(x)]=0; w=np.exp(r.normal(0,1,12)); F=dict(KM=sp.KaplanMeier,NA=sp.NelsonAalen,FH=sp.FlemingHarrington); g=np.array([1.,5,10,15,40]); xs=np.sort(x)
for k,f in F.items():
    for tag,kw in(("plain",{}),("w",dict(w=w)),("w=1",dict(w=np.ones(12))),("w=2.5",dict(w=np.full(12,2.5)))):
        m=f.fit(x,c=c,**kw); say(f"{k} {tag} R",lambda:m.R); say(f"{k} {tag} var",lambda:m.greenwood)
        for on in("sf","ff","Hf"): say(f"{k} {tag} cb {on}",lambda:m.cb(np.r_[g,xs[-2:]],on=on))
        for on in ("log-log","plain","log","logit"): say(f"{k} {tag} cb {on}",lambda:m.cb(xs[-3:],bound_type="exp" if on=="log-log" else on))
        say(f"{k} {tag} q",lambda:m.quantile_cb([.1,.5,.9,.99])); say(f"{k} {tag} rmst",lambda:m.rmst(12.)["se"]); say(f"{k} {tag} rmst last",lambda:m.rmst(float(xs[-1]))["se"]); say(f"{k} {tag} mean_cb",lambda:m.mean_cb()); say(f"{k} {tag} cs",lambda:m.cs_cb([1.,5.,30.],3.)); say(f"{k} {tag} hf",lambda:m.hf(xs[-3:])); say(f"{k} {tag} mean",lambda:m.mean())
        say(f"{k} {tag} saved",lambda:np.asarray((q:=sp.from_dict(json.loads(json.dumps(m.to_dict())))).cb(xs[-3:])))
    m=f.fit(x,c=c,w=w); m2=f.fit(x*1.3,c=c,w=w[::-1]); say(f"{k} diff",lambda:list(np.ravel([v for v in vars(m.sf_diff(m2,8.)).values() if np.isscalar(v) and not isinstance(v,(str,bool))])) if hasattr(m,"sf_diff") else "none")
for how in("MPP","MSE"):
    for h in("Nelson-Aalen","Kaplan-Meier","Fleming-Harrington","Turnbull","Blom"):
        for D in(sp.Weibull,sp.LogNormal): say(f"{how} {h} {D.name}",lambda:D.fit(x,c=c,w=w,how=how,heuristic=h).params if how=="MPP" else D.fit(x,c=c,w=w,how=how).params)
for l,ww in(("huge first",np.r_[1e16,np.ones(5)]),("tiny survivor",np.r_[1,1,1,1,1.,1e-18]),("huge last",np.r_[np.ones(5),1e16]),("1e-300",np.r_[1,1,1,1,1.]*1e-200),("falling",10.**-np.arange(0,18,3.)),("rising",10.**np.arange(0,18,3.)),("zero",np.r_[1,1,1,1,0.,1])):
    X=np.arange(1.,len(ww)+1)
    for k,f in F.items(): say(f"{k} {l}",lambda:np.c_[(m:=f.fit(X,w=ww)).R,m.greenwood,m.cb(X)]); 
    say(f"KM {l} last withdrawn",lambda:np.c_[(m:=sp.KaplanMeier.fit(X,c=(X==X[-1])*1,w=ww)).R,m.greenwood])
    say(f"AJ {l}",lambda:sp.CompetingRisks.fit(X,np.array((["a","b"]*4)[:len(X)],object),w=ww).cif_var)

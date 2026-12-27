"""Whether standard errors outlive a copy, pickle and saving."""
import numpy as np,surpyval as sp,copy,pickle,json,warnings; warnings.simplefilter("ignore")
r=np.random.default_rng(3); n=40; Z=np.round(r.normal(size=(n,2))*1024)/1024; Z=np.c_[Z[:,0],Z[:,0]+2.**-20*Z[:,1]]; x=10*r.weibull(1.5,n)*np.exp(-.4*Z[:,0]); c=(np.arange(n)%5==0)*1; w=r.uniform(.5,2,n)
for F in (sp.WeibullPH,sp.WeibullAFT):
    for kn,kw in (("",{}),("center",dict(center=True)),("w",dict(w=w)),("alias",dict(Z=np.c_[Z,Z[:,0]*2]))):
        kw=dict(kw); z=kw.pop("Z",Z); m=F.fit(x,z,c=c,**kw); se=m.standard_errors(); d=lambda q:"%.1e"%np.nanmax(abs(q.standard_errors()/se-1))
        t=lambda f:(d(f()) if True else 0)
        def t(f):
            try: return d(f())
            except Exception as e: return type(e).__name__
        out={"copy":d(copy.copy(m)),"deepcopy":d(copy.deepcopy(m)),"pickle":d(pickle.loads(pickle.dumps(m))),"dict":t(lambda:type(m).from_dict(m.to_dict())),"json":t(lambda:sp.from_dict(json.loads(json.dumps(m.to_dict()))))}
        fresh=F.fit(x,z,c=c,**kw); fresh=pickle.loads(pickle.dumps(fresh)); out["pickle before asked"]=d(fresh)
        fresh=F.fit(x,z,c=c,**kw); out["dict before asked"]=t(lambda:type(m).from_dict(fresh.to_dict()))
        q=m.with_params(m.params) if hasattr(m,"with_params") else None
        if q is not None:
            try: out["with_params same"]=(d(q),getattr(q,"optimizer",0),q.maximum)
            except Exception as e: out["with_params same"]=type(e).__name__+str(e)[:80]
            q=m.with_params(np.array(m.params)*1.05)
            try: out["with_params moved"]=(getattr(q,"optimizer",0),q.maximum,(q.standard_errors()/se).round(2).tolist())
            except Exception as e: out["with_params moved"]=type(e).__name__+": "+str(e)[:80]
        print(F.fit.__self__.name if hasattr(F,"name") else F, kn, getattr(m,"optimizer",0),{k:v for k,v in out.items() if "same" not in k and "moved" not in k})

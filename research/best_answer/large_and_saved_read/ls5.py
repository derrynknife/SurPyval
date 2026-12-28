# saved with data and read back: the first thing asked is a bound; against the fit's own. seeds first
import warnings; warnings.simplefilter("ignore")
import json, numpy as np, surpyval as sp, time
def rt(m): return sp.from_dict(json.loads(json.dumps(m.to_dict(with_data=True))))
r=np.random.default_rng(111); x=np.round(r.weibull(1.6,30)*10+.5,2); c=(r.random(30)<.3).astype(int); t0=np.where(r.random(30)<.5,x*.3,-np.inf)
J=dict(plain=dict(x=x,c=c),n=dict(x=x,c=c,n=r.integers(1,4,30)),tl=dict(x=x,c=c,tl=t0),interval=dict(x=np.c_[x,x*1.2],c=np.full(30,2)),lfp=dict(x=x,c=np.where(np.arange(30)<12,1,0),lfp=True),zi=dict(x=np.r_[0,0,0,x],c=np.r_[0,0,0,c],zi=True),offset=dict(x=x+20,offset=True),fixed=dict(x=x,c=c,fixed={"beta":1.4}),w=dict(x=x,c=c,w=r.uniform(.5,1.5,30)))
asks=dict(cb_lr=lambda m:m.cb([5.,9.],method="lr"),q_lr=lambda m:m.quantile_cb([.2],method="lr"),q=lambda m:m.quantile_cb([.2]),check=lambda m:(m.maximum_check().status,),mean=lambda m:m.mean_cb())
def g(f,m):
    try: return np.asarray(f(m))
    except Exception as e: return type(e).__name__+str(e)[:70]
T=time.time()
for k,d in J.items():
    try: m=sp.Weibull.fit(**d)
    except Exception as e: print(k,repr(e)[:80]); continue
    for a,f in asks.items():
        u,v=g(f,m),g(f,rt(m))
        ok=(u==v) if isinstance(u,str) or isinstance(v,str) else (np.allclose(u,v,rtol=1e-6,equal_nan=True) if u.dtype.kind=="f" else (u==v).all())
        if not ok or isinstance(u,str): print(k,a,"same" if ok else "DIFFERS",u,v)
print("single done %.0f"%(time.time()-T))
e=r.integers(1,3,30).astype(object); e[c==1]=None
m=sp.ParametricCompetingRisks.fit(x=x,c=c,e=e,dist=sp.Weibull) if hasattr(sp,"ParametricCompetingRisks") else None
if m is not None:
    for on in("cif","sf"):
        f=lambda q:q.cb([5.],on=on,method="lr") if on=="sf" else q.cif_cb([5.],1,method="lr")
        print(on,g(f,m),g(f,rt(m)))

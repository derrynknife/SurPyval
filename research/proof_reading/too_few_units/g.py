"""Every bound of a weighted regression with one unit alone in its group:
at another group, at that group, over all units; fitted and loaded."""
import numpy as np,surpyval as sp,warnings,json,sys,pickle; warnings.simplefilter("ignore"); print(sp.__file__)
r=np.random.default_rng(4); N=200; x=r.weibull(2,N)*10; c=(r.random(N)<.3)*1; w=r.gamma(3,1,N); g=r.normal(size=N); s=r.integers(0,3,N); c[:2]=0
Z=np.column_stack([g,np.eye(3)[s][:,1:],np.zeros(N)]); Z[0,1:]=[0,0,1]; A=[[.3,1,0,0]]; B=[[.3,0,0,1.]]
res={}; f=sys.argv[1]; old=None if "u0" in sp.__file__ else pickle.load(open(f,"rb"))
def cls(v):
    v=np.asarray(v,float); return "nan" if np.isnan(v).all() else ("part nan" if np.isnan(v).any() else "number")
def ask(m,l,fn):
    try: v=np.asarray(fn(),float); t=cls(v)
    except Exception as e: v=None; t=type(e).__name__+": "+str(e)[:110]
    if old is None: res[l]=v; return
    o=old.get(l); same=v is not None and o is not None and v.shape==o.shape and np.array_equal(v,o,equal_nan=True)
    print("  ",l,"|",t,"| same bits" if same else ("| was "+("refused" if o is None else cls(o))+(" max rel %.1e"%np.nanmax(np.abs(v/o-1)) if v is not None and o is not None and v.shape==o.shape and not np.isnan(v).all() else "")))
for F in sys.argv[2:]:
    zz=Z; cc=c; xx=x
    if "Cure" in F: xx=np.minimum(x,60.); cc=c.copy(); late=r.random(N)<.35; late[:2]=False; xx=np.where(late,60.,x); cc=np.where(late,1,c)
    try: M=getattr(sp,F).fit(xx,zz,c=cc,w=w)
    except Exception as e: print(F,type(e).__name__,str(e)[:150]); continue
    for how in("fitted","loaded"):
        m=M if how=="fitted" else sp.from_dict(json.loads(json.dumps(M.to_dict())))
        for lab,z in(("other",A),("that",B)):
            for nm,fn in(("cb sf",lambda:m.cb([5.,9],z*2)),("cb hf",lambda:m.cb([5.],z,on="hf")),("cb Hf",lambda:m.cb([5.],z,on="Hf")),("cb df",lambda:m.cb([5.],z,on="df")),("cb robust",lambda:m.cb([5.],z,robust=True)),("quantile",lambda:m.quantile_cb(.4,z)),("mean",lambda:m.mean_cb(z)),("rmst",lambda:m.rmst_cb(8.,z)),("cs",lambda:m.cs_cb([5.],[3.],z)),("cb_tvc",lambda:m.cb_tvc([5.],[0.,2],[z[0],z[0]])),("rmst_diff",lambda:[float(v) for v in np.ravel(list(m.rmst_diff(8.,z,[[.1,0,1,0]]).values()) if isinstance(m.rmst_diff(8.,z,[[.1,0,1,0]]),dict) else m.rmst_diff(8.,z,[[.1,0,1,0]])) if np.isscalar(v)]),("cure_cb",lambda:m.cure_fraction_cb(z))):
                ask(m,f"{F} {how} {lab} {nm}",fn)
        for nm,fn in(("rescaled se",lambda:m.rescale_time(3.).standard_errors()),("rescaled cb",lambda:m.rescale_time(3.).cb([15.],A)),("rescaled cb that",lambda:m.rescale_time(3.).cb([15.],B)),("se",m.standard_errors),("robust se",m.robust_standard_errors),("adjusted",lambda:sp.adjusted_survival(m,[5.],Z).cb([5.])),("summary",lambda:m.summary()["se(coef)"]),("params",lambda:[m.param_cb(q) for q in m.parameter_names])): ask(m,f"{F} {how} {nm}",fn)
if old is None: pickle.dump(res,open(f,"wb"))

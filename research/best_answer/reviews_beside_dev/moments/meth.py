import numpy as np,surpyval as sp,warnings,json,pickle,inspect,sys; import matplotlib; matplotlib.use("Agg")
r=np.random.default_rng([9962,1]); n=30; Z=r.normal(size=(n,2)); x=np.exp(1+Z@[.4,-.3]+.5*r.normal(size=n)); z=np.array([[.1,.2]])
def show(o):
    try: return str(np.round(np.asarray(o,float),4).tolist())[:90]
    except Exception: return (type(o).__name__+" "+str(o).replace("\n"," / "))[:110]
for nm,L,how in (("LL",sp.AFT(sp.LogLogistic),"MPS"),("LN",sp.LogNormalAFT,"MOM")):
    m=L.fit(x,Z,how=how); mle=L.fit(x,Z)
    A={"sf":([3.],z),"ff":([3.],z),"df":([3.],z),"hf":([3.],z),"Hf":([3.],z),"qf":([.5],z),"cs":([3.],[1.],z),"mean":(z,),"cb":([3.],z),"quantile_cb":([.5],z),"mean_cb":(z,),"param_cb":("coef_0",),"random":(3,z)}
    for a in sorted(k for k in dir(m) if not k.startswith("_")):
        try: f=getattr(m,a)
        except Exception as e: print(nm,a,"PROPERTY",type(e).__name__,str(e)[:200]); continue
        if not callable(f):
            g=getattr(mle,a,None)
            if a in("maximum","maximum_gap","how","optimizer","hess_inv","covariance","res"): print(nm,a,"=",show(f))
            continue
        if a in("fit","from_dict","from_json","ax"): continue
        out=[]
        for t,mm in ((how,m),("MLE",mle)):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: out.append("ok "+show(getattr(mm,a)(*A.get(a,()))))
                except Exception as e: out.append(type(e).__name__+" "+str(e)[:200])
        print(nm,a,"|",out[0],"| MLE:",out[1][:70])
    for a,k in (("cb",dict(method="bootstrap",n_boot=20,random_state=1)),("cb",dict(method="lr")),("mean_cb",dict(method="bca",n_boot=20,random_state=1)),("quantile_cb",dict(method="bootstrap",n_boot=20,random_state=1)),("param_cb",dict(method="bca",n_boot=20,random_state=1)),("param_cb",dict(method="lr"))):
        try: print(nm,a,k.get("method"),show(getattr(m,a)(*A[a],**k)))
        except Exception as e: print(nm,a,k.get("method"),type(e).__name__,str(e)[:160])
    q=sp.from_dict(json.loads(json.dumps(m.to_dict()))); print("restored",q.how,q.maximum,np.array_equal(q.params,m.params),repr(q)==repr(m)); 
    try: q.param_cb("coef_0")
    except Exception as e: print("restored bound",str(e)[:200])
    print(repr(pickle.loads(pickle.dumps(m))))
    b=m.bootstrap(4,random_state=1) if hasattr(m,"bootstrap") else None
    if b is not None: print("bootstrap models",[getattr(v,"how","?") for v in getattr(b,"models",[])][:3],type(b).__name__)

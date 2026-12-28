# parameter bounds and quantile bounds with and without the formulas, seven laws in windows, offsets, known hazard... seeds first
import sys,warnings,collections,time,pickle,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _far_windows as F
near=[]; f=F.ll_far_out; mode=[1]; used=[0]; past=[]
def spy(data,ways,name,own,gamma,hr):
    if not mode[0]: return None
    near.append(gamma>=min([np.inf]+[a.min() for a in(data.x_o,data.x_l,data.x_il) if len(a)])) if gamma else None; v=f(data,ways,name,own,gamma,hr); used[0]+=v is not None
    if v is not None and gamma and name in("Weibull_","LogNormal_","LogLogistic_"):
        shut=min([np.inf]+[a.min() for a in(data.x_o,data.x_l,data.x_ir) if len(a)]+([np.min(data.x_tr[data.mask_r])] if data.mask_r.any() else []))
        if gamma>=shut: past.append((name,own,gamma,shut,v))
    return v
F.ll_far_out=spy; L=("Weibull","Gumbel","GumbelLEV","Normal","LogNormal","Logistic","LogLogistic"); part,P,end=int(sys.argv[1]),int(sys.argv[2]),time.time()+float(sys.argv[3]); O={}; s=part
def bounds(D,x,kw,al):
    try: m=D.fit(x,**kw)
    except Exception as e: return type(e).__name__
    out={"params":np.array(m.params).tolist(),"label":m.maximum}
    for nm in [*m.parameter_names,*(["gamma"] if kw.get("offset") else [])]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: out[nm]=np.ravel(m.param_cb(nm,alpha_ci=al,method="lr")).tolist()
            except Exception as e: out[nm]=type(e).__name__
            out[nm+" said"]=sorted(str(i.message)[:60] for i in w)
    for nm,g in(("q",lambda:m.quantile_cb([.1,.9],alpha_ci=al,method="lr")),("sf",lambda:m.cb([np.median(x)],on="sf",alpha_ci=al,method="lr"))):
        try: out[nm]=np.ravel(g()).tolist()
        except Exception as e: out[nm]=type(e).__name__
    return out
while time.time()<end:
    r=np.random.default_rng([133,s]); nm=("Weibull","LogNormal","LogLogistic")[s%3]; D=getattr(sp,nm); n=int(r.integers(4,9)); pos=nm in("Weibull","LogNormal","LogLogistic")
    y=np.exp(r.normal(1,.5,n)) if pos else r.normal(10,2,n); a,b=np.quantile(y,[0,1]); wd=b-a; tl=(a-.1*wd*r.random()) if r.random()<.6 else None; tr=b+.1*wd*r.random(); 
    if pos and tl is not None: tl=max(tl,1e-3)
    c=r.choice([0,0,1,-1,-1],n); kw=dict(c=c,tr=tr)
    if tl is not None: kw["tl"]=tl
    if pos and r.random()<2: kw["offset"]=True
    R=[]
    for md in(1,):
        mode[0]=md; used[0]=0; q0=len(past); t=time.time(); v=bounds(D,y,kw,[.05,.2,.01][s%3]); R.append((v,time.time()-t,used[0],len(past)-q0))
    O[s]=((nm,kw,y),R); pickle.dump((O,past[:200]),open("../wv11_%d.pkl"%part,"wb")); s+=P
print(len(O),"calls with an offset",len(near),"past the first row",sum(near),"past what is known",len(past),past[:3])

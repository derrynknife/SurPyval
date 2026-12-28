# bounds in a unit of 1 beside the same ages in 2^-20, 2^-40 and 1e-7; options; base and branch. seeds first
import sys,time,warnings,collections,copy,pickle,json,numpy as np,surpyval as sp
print(sp.__file__); C=collections.Counter(); end=time.time()+float(sys.argv[1]); part,P=int(sys.argv[2]),int(sys.argv[3]); T=collections.Counter()
import signal
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late)
def heard(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=np.ravel(np.asarray(f(),float))
        except Exception as e: v=type(e).__name__+": "+str(e)[:160]
    return v,[str(i.message) for i in w]
class Own(type(sp.Normal)): pass
L=[("Normal",{}),("Logistic",{}),("Gumbel",{}),("GumbelLEV",{}),("Weibull",dict(offset=1)),("LogNormal",dict(offset=1)),("Gamma",dict(offset=1)),("Normal",dict(lfp=1)),("Weibull",dict(offset=1,lfp=1)),("Normal",dict(fixed="sigma")),("Weibull",dict(zi=1)),("Weibull",{}),("LogLogistic",{}),("Rayleigh",{}),("Exponential",dict(offset=1)),("Beta4",dict(ends=1)),("Uniform",{}),("Gumbel",dict(w=1)),("Normal",dict(tr=1,tl=1)),("InverseGaussian",{}),("Own",{}),("GumbelLEV",dict(lfp=1,tl=0)),("GeneralizedGamma",{}),("Gompertz",{}),("Logistic",dict(fixed="sigma"))]
for s in range(part,10**6,P):
    if time.time()>end: break
    r=np.random.default_rng([146,s]); nm,o=L[(s//P)%len(L)]; n=int(r.integers(8,25)); x=np.round(3+6*r.weibull(1.8,n),2); c=(r.random(n)<.25).astype(int); c[0]=0
    if nm in("Uniform",): c[:]=0
    D=Own("Normal2" ) if nm=="Own" else getattr(sp,nm); al=[.05,.2,.01][int(r.integers(3))]; bd=["two-sided","lower","upper"][int(r.choice([0,0,1,2]))]
    def fit(u):
        kw=dict(c=c); X=x*u
        for k in("offset","lfp"):
            if o.get(k): kw[k]=True
        if o.get("zi"): kw["zi"]=True; X=np.r_[0.,0.,X]; kw["c"]=np.r_[0,0,c]
        if o.get("fixed"): kw["fixed"]={"sigma":2.5*u}
        if o.get("ends"): kw["fixed"]={"a":2*u,"b":(x.max()+3)*u}
        if o.get("w"): kw["w"]=.5+r0.random(n)
        if o.get("tr"): kw["tl"],kw["tr"]=2.*u,(x.max()+1)*u
        return D.fit(X,**kw)
    R={}
    for u in(1.,2.**-20,2.**-40,1e-7):
        r0=np.random.default_rng(s); signal.alarm(60)
        try:
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); m=fit(u)
            q=[*m.parameter_names,*(["gamma"] if o.get("offset") else [])]; roles=dict(zip(m.parameter_names,getattr(D,"_time_roles",None) or [None]*9)); roles["gamma"]="time"
            t0=time.time(); d={("param",k):heard(lambda:m.param_cb(k,method="lr",alpha_ci=al,bound=bd)) for k in q}
            t=np.array([4.,7.,11.])*u
            d["qf"]=heard(lambda:m.quantile_cb([.1,.5,.9],method="lr",alpha_ci=al,bound=bd)); d["mean"]=heard(lambda:m.mean_cb(method="lr",alpha_ci=al,bound=bd))
            for k in("sf","ff","Hf","hf","df"): d[k]=heard(lambda:m.cb(t,on=k,method="lr",alpha_ci=al,bound=bd))
            try: d["mrl"]=heard(lambda:m.mrl_cb(t,method="lr",alpha_ci=al,bound=bd))
            except AttributeError: pass
            d["rmst"]=heard(lambda:m.rmst_cb(t,method="lr",alpha_ci=al,bound=bd))
            T[u]+=time.time()-t0; R[u]=(m,d,roles)
        except Late: C["cut at 60 s"]+=1; break
        except Exception as e: C["fit",nm,type(e).__name__]+=1; break
        finally: signal.alarm(0)
    if 1. not in R: continue
    m1,d1,_=R[1.]
    for u in list(R)[1:]:
        m,d,roles=R[u]
        if m.maximum!=m1.maximum or abs(float(m.neg_ll())-float(m1.neg_ll())+ (0))>1e9: C["label differs"]+=1; continue
        for k in d1:
            a,b=d1[k][0],d[k][0]; role=roles.get(k[1]) if isinstance(k,tuple) else {"qf":"time","mean":"time","mrl":"time","rmst":"time","ff":"shape","Hf":"shape","hf":"rate","df":"rate","sf":"shape"}[k]; g=" ".join(k) if isinstance(k,tuple) else k; tag=(k[0]+" "+str(role)) if isinstance(k,tuple) else k
            if isinstance(a,str) or isinstance(b,str):
                w="raised alike" if type(a)==type(b) else "RAISED ONE"
                C[tag,w]+=1
                if w!="raised alike": print(s,nm,o,"u %.1e"%u,g,"1:",a,"| u:",b,flush=True)
                continue
            z=b/u if role=="time" else b*u if role=="rate" else b-np.log(u) if role=="log_time" else b
            ok=np.allclose(z,a,rtol=1e-5,atol=1e-7,equal_nan=True); C[tag,"same" if ok else "DIFFERS"]+=1
            if not ok: print(s,nm,o,"u %.1e"%u,g,al,bd,m.maximum,"1:",a,"| u, scaled:",z,flush=True)
    if s%P==0 and False: pass
for k,v in sorted(C.items(),key=str): print("  ",k,v)
print("seconds by unit",dict(T))

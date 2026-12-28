"""run.py shard of out : the same cases whatever version is on the path."""
import json,sys,time,signal,warnings,numpy as np
import surpyval as sp
warnings.simplefilter("ignore")
INF=np.inf
LOC=("Normal","Logistic","Gumbel","GumbelLEV")
SHAPE={"Weibull":"beta","LogNormal":"sigma","LogLogistic":"beta","Normal":"sigma","Logistic":"sigma","Gumbel":"sigma","GumbelLEV":"sigma","Gompertz":None,"Gamma":"alpha"}
def draw(rng,law,size):
    k=int({"tiny":rng.integers(2,7),"small":rng.integers(7,16),"mid":rng.integers(20,60),"big":300}[size])
    sc=float(rng.choice([1e-3,1,50,2e4])); b=float(rng.choice([.6,1,2,5]))
    if law in LOC: x=sc*(8+1.5*rng.gumbel(size=k))
    elif law=="Beta": x=rng.beta(2,3,k)
    else: x=sc*rng.weibull(b,k)
    return x,sc
def rnd(x,s=3):
    x=np.asarray(x,float); return np.array([float(f"{v:.{s}g}") for v in x])
def cases0():
    i=0
    def add(**k):
        nonlocal i; k["id"]=i; i+=1; return k
    M=("Weibull","Gumbel","GumbelLEV","Gompertz","Exponential","Rayleigh")
    opts=["plain","plain","tied","fixed","offset","zi","lfp","w","late","tl","tr","both","zi+lfp","hr","zi+late","unit"]
    for law in M:
        for o in opts:
            for c in ("none","right","mix","interval"):
                for size in ("tiny","small","mid"):
                    if law not in("Weibull","Gompertz") and size=="mid" and c in("mix",): continue
                    yield add(t="one",law=law,how="MLE",o=o,c=c,size=size)
    P=("Weibull","LogNormal","LogLogistic","Normal","Logistic","Gumbel","GumbelLEV","Exponential","Rayleigh","Uniform","Gamma","Gompertz","BirnbaumSaunders","ExpoWeibull")
    for law in P:
        for o in("plain","tied","fixed","offset","tl","tr","both","w","zi"):
            for c in("none","right","mix"):
                for size in("tiny","small","mid"):
                    yield add(t="one",law=law,how="MPS",o=o,c=c,size=size)
    for law in P+("InverseGaussian","Beta"):
        for o in("plain","tied","fixed","offset","w","tl"):
            for size in("tiny","small","mid"):
                yield add(t="one",law=law,how="MOM",o=o,c="none",size=size)
    for law in("WeibullPH","WeibullAFT"):
        for o in("plain","plain","tied","fixed","w","late","tl","tr","both","group","two","center"):
            for c in("none","right","mix","interval"):
                for size in("small","mid","big"):
                    yield add(t="reg",law=law,how="MLE",o=o,c=c,size=size)
def cases():
    i=5000
    def add(**k):
        nonlocal i; k["id"]=i; i+=1; return k
    for r in range(3):
        for law in("Weibull","Gompertz","Exponential","Rayleigh"):
            for c in("none","right","interval"):
                for size in("small","mid"): yield add(t="one",law=law,how="MLE",o="zi+late",c=c,size=size)
        for h in("MLE","MPS"):
            for c in("none","right","mix"):
                for size in("tiny","small","mid"): yield add(t="one",law="Gompertz",how=h,o="fixed",c=c,size=size)
        for law in("Weibull","LogNormal","Gumbel","Normal"):
            for c in("none","right","mix"): yield add(t="one",law=law,how="MPS",o="fixed",c=c,size="tiny")
class Late(Exception): pass
def bell(*a): raise Late("60 s")
signal.signal(signal.SIGALRM,bell)
def tried(f,limit=60):
    t=time.perf_counter(); signal.alarm(limit)
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); v=f()
        r={"v":v,"w":[str(k.message)[:160] for k in w]}
    except Exception as e: v=None; r={"e":f"{type(e).__name__}: {str(e)[:200]}"}
    finally: signal.alarm(0)
    r["t"]=time.perf_counter()-t; return r
def lst(a): return np.asarray(a,float).ravel().tolist()
def data_of(k):
    rng=np.random.default_rng([912800,k["id"]]); o=k["o"]; law=k["law"]
    fam=law[:-2] if law.endswith("PH") else law[:-3] if law.endswith("AFT") else law
    x,sc=draw(rng,fam,k["size"]); N=len(x); kw={}
    Z=None
    if k["t"]=="reg":
        if o=="group": Z=rng.integers(0,2,(N,1)).astype(float)
        else: Z=np.round(rng.normal(size=(N,2 if o=="two" else 1)),2)
        x=x*np.exp(.4*Z[:,0])
    if o=="tied": x=rnd(x,1 if k["size"]!="tiny" else 2); kw["n"]=rng.integers(1,4,N).tolist()
    else: x=rnd(x,3)
    if law not in LOC and law!="Beta": x=np.maximum(x,sc*1e-3)
    q=np.quantile(x,[.1,.25,.5,.75,.9])
    lo=float(np.min(x)); hi=float(np.max(x)); span=max(hi-lo,abs(hi)*.1)
    if o in("tl","both","zi+late"): kw["tl"]=lo-.15*span if law in LOC else lo*.8
    if o in("tr","both"): kw["tr"]=hi+.15*span
    if o in("late",): 
        t=x-rng.uniform(.2,1,N)*(span if law in LOC else x); t[rng.random(N)<.4]=-INF if law in LOC else 0.; kw["tl"]=t.tolist()
    c=np.zeros(N,int); xs=x.tolist()
    if k["c"] in("right","mix"): c[rng.random(N)<.3]=1
    if k["c"]=="mix": c[rng.random(N)<.2]=-1
    if k["c"]=="interval":
        pick=rng.random(N)<.4; c[pick]=2
        up=x+(.1*span if law in LOC else .3*x)
        if "tr" in kw: up=np.minimum(up,kw["tr"])
        xs=[[a,b] if p else [a,a] for a,b,p in zip(x,up,pick)]
    if o.startswith("zi"):
        z=int(rng.integers(1,4)); xs=[[0.,0.]]*z+xs if k["c"]=="interval" else [0.]*z+xs; c=np.r_[np.zeros(z,int),c]; kw["zi"]=True
        if "tl" in kw: kw["tl"]=[-INF]*z+[kw["tl"]]*N
        if Z is not None: Z=np.r_[np.zeros((z,Z.shape[1])),Z]
    if "lfp" in o: kw["lfp"]=True
    if o=="offset": kw["offset"]=True
    if o=="w": kw["w"]=np.round(rng.uniform(.3,2,N),2).tolist()
    if o=="hr": kw["hr"]=1.7
    if o=="fixed":
        nm={"Exponential":("failure_rate",1/q[2] if q[2] else 1),"Rayleigh":("sigma",q[2]),"Uniform":("a",lo-.1*span),"Beta":("alpha",2.),"BirnbaumSaunders":("alpha",.7),"InverseGaussian":("mu",float(x.mean())),"ExpoWeibull":("beta",1.3),"Gompertz":("shape",.8/q[2])}.get(fam)
        if nm is None: nm=(SHAPE[fam],2. if fam not in LOC else .3*span)
        kw["fixed"]={nm[0]:float(nm[1])}
    if o=="center": kw["center"]=True
    if np.any(c): kw["c"]=c.tolist()
    if o=="late" and k["c"]=="mix": kw["tl"]=[(-INF if law in LOC else 0.) if cc==-1 else t for cc,t in zip(c,kw["tl"])]
    return xs,Z,kw,q
def one(k):
    xs,Z,kw,q=data_of(k); D=getattr(sp,k["law"]); out={"k":k}
    a=dict(kw)
    if k["how"]!="MLE": a["how"]=k["how"]
    f=(lambda:D.fit(xs,**a)) if Z is None else (lambda:D.fit(xs,Z,**a))
    r=tried(f); m=r.pop("v",None); out["fit"]=r
    if m is None: return out
    out.update(p=lst(m.params),max=str(m.maximum),opt=str(getattr(m,"optimizer",None)),gap=getattr(m,"maximum_gap",None))
    for nme in("gamma","lfp_p","f0"): 
        if hasattr(m,nme): out[nme]=float(getattr(m,nme))
    if k["how"]=="MLE" : out["nll"]=tried(lambda:float(m.neg_ll()))
    elif k["how"]=="MPS": out["obj"]=float(m.res.fun) if getattr(m,"res",None) is not None else None
    z=(np.zeros(Z.shape[1]),) if Z is not None else ()
    g=[float(v) for v in q[1:4]]
    out["pred"]=tried(lambda:lst([m.sf(g,*z),m.hf(g,*z)]))
    out["quant"]=tried(lambda:lst(m.qf([.1,.5,.9],*z)))
    out["mean"]=tried(lambda:lst(m.mean(*z)))
    out["se"]=tried(lambda:lst(list(m.standard_errors().values()) if isinstance(m.standard_errors(),dict) else m.standard_errors()))
    out["wald"]=tried(lambda:lst(m.cb(g,*z)))
    out["lr"]=tried(lambda:lst(m.cb(g[1:2],*z,method="likelihood-ratio")) if LRNAME is None else lst(m.cb(g[1:2],*z,method=LRNAME)))
    if k["id"]%3==0: out["boot"]=tried(lambda:lst(m.cb(g[1:2],*z,method="bootstrap",n_boot=25,random_state=3)))
    out["pcb"]=tried(lambda:lst([m.param_cb(n) for n in m.dist.parameter_names]))
    out["plr"]=tried(lambda:lst(m.param_cb(m.dist.parameter_names[-1],method="lr")))
    return out
LRNAME="lr"
if __name__=="__main__":
    s,of,path=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    lim=int(sys.argv[4]) if len(sys.argv)>4 else 1
    with open(path,"w") as fh:
        for k in cases():
            if k["id"]%lim or (k["id"]//lim)%of!=s: continue
            try: r=one(k)
            except Exception as e: r={"k":k,"broken":f"{type(e).__name__}: {e}"}
            fh.write(json.dumps(r,default=str)+"\n"); fh.flush()

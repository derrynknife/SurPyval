"""sweep.py shard of out seeds: bounds with covariates near 30, 300, -300 and with the middle taken off."""
import json,sys,time,signal,warnings,zlib,numpy as np,surpyval as sp
MODELS={"WeibullPH":sp.WeibullPH,"ExponentialPH":sp.PH(sp.Exponential),"LogNormalPH":sp.PH(sp.LogNormal),"GompertzPH":sp.PH(sp.Gompertz),
"WeibullAFT":sp.WeibullAFT,"LogNormalAFT":sp.LogNormalAFT,"LogLogisticAFT":sp.AFT(sp.LogLogistic),"GammaAFT":sp.AFT(sp.Gamma),
"LogisticPO":sp.LogisticPO,"LogLogisticPO":sp.PO(sp.LogLogistic),"WeibullPO":sp.PO(sp.Weibull),"WeibullAH":sp.AH(sp.Weibull),"ExponentialAH":sp.AH(sp.Exponential),
"WeibullFrailty":sp.WeibullFrailty,"ExponentialFrailty":sp.ExponentialFrailty,"GammaFrailty":sp.GammaFrailty,"LogNormalFrailty":sp.LogNormalFrailty}
class Late(Exception): pass
def bell(*a): raise Late("40 s")
signal.signal(signal.SIGALRM,bell)
def tried(f):
    t=time.time(); signal.alarm(40); w=[]
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); r={"v":np.asarray(f(),float).ravel().tolist()}
    except Exception as e: r={"e":f"{type(e).__name__}: {str(e)[:120]}"}
    finally: signal.alarm(0)
    r["w"]=[str(q.message)[:110] for q in w]; r["t"]=round(time.time()-t,2); return r
def data(name,seed):
    r=np.random.default_rng([seed,zlib.crc32(name.encode())%10**6,2532]); N=int(r.choice([6,8,12,20,40])); p=int(r.choice([1,1,2])); wide=float(r.choice([.1,.5,2.]))
    Z=wide*r.normal(size=(N,p)); b=r.normal(size=p)/wide*r.choice([.3,1.,2.])
    y=Z@b; e=r.logistic(size=N)*.5; x=np.exp(3+(.5*e-.5*y if "PO" in name or "AFT" in name else (np.log(r.exponential(size=N))-y)/2))
    if "AH" in name: x=np.exp(3)*r.weibull(1.6,N)
    c=(r.random(N)<.25)*1
    if name=="LogisticPO": x=np.log(x)*8
    kw={}
    if "Frailty" in name: kw["groups"]=np.repeat(np.arange(N),3)[:N] if N>=12 else np.arange(N)//2
    elif r.random()<.3: c[r.random(N)<.2]=-1
    if (c==0).sum()<3: c[:3]=0
    return x,Z,c,kw,wide
def bounds(M,x,Z,c,kw,s,name):
    out={}; F=tried(lambda:[0]) ; m=None
    def fit():
        nonlocal m; m=M.fit(x,Z=Z+s,c=c,**kw); return [m.neg_ll()]
    out["fit"]=tried(fit)
    if m is None: return out
    out["max"]=str(m.maximum); ns=[n for n in m.parameter_names if n.startswith("coef")] if hasattr(m,"parameter_names") else [f"coef_{i}" for i in range(Z.shape[1])]
    for n in ns:
        for how in("wald","lr"): out[f"{n} {how}"]=tried(lambda:m.param_cb(n,method=how))
    t=[float(np.median(x))]; z=np.full(Z.shape[1],s)
    for how in("wald","lr"): out[f"sf {how}"]=tried(lambda:m.cb(t,Z=z,on="sf",method=how))
    return out
if __name__=="__main__":
    sh,of,path=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; lo,hi=map(int,sys.argv[4].split("-")); given=sys.argv[5]=="given"
    with open(path,"a") as fh:
        j=0
        for seed in range(lo,hi):
            for name,M in MODELS.items():
                j+=1
                if j%of!=sh: continue
                x,Z,c,kw,wide=data(name,seed); S=[30.,300.,-300.][seed%3]
                r={"model":name,"seed":seed,"shift":S,"N":len(x),"p":Z.shape[1],"wide":wide}
                r["given"]=bounds(M,x,Z,c,kw,S,name)
                if not given: r["off"]=bounds(M,x,Z,c,kw,0.,name)
                fh.write(json.dumps(r)+"\n"); fh.flush()

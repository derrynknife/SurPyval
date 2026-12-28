# refits together beside one by one: params, counts, messages, bounds, over many kinds of rows. seeds first
import sys,time,copy,warnings,collections,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _bootstrap as B
print(sp.__file__); C=collections.Counter(); W=[0,0]; T=[0,0]; end=time.time()+float(sys.argv[1]); part=int(sys.argv[2]); real=B._solved_together; used=[0]
def on(*a):
    v=real(*a); used[0]+=v is not None; return v
def heard(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:200]
    return v,sorted(str(i.message) for i in w)
def ways(m,s,al,g):
    out={}; b,said=heard(lambda:m.bootstrap(40,random_state=s)); out["boot"]=((b.params,(len(b.models),b.failed,b.no_estimate,b.no_maximum,b.unverified,b.failures if hasattr(b,"failures") else None)) if not isinstance(b,str) else b,said)
    k=m.dist.parameter_names; x=np.asarray(m.data["x"] if isinstance(m.data,dict) else m.data.x,float); q=[float(np.median(x)),float(np.max(x))*1.01]
    for nm,f in {"sf":lambda:m.cb(q,on="sf",method="bootstrap",n_boot=40,random_state=s,alpha_ci=al),"Hf bca":lambda:m.cb(q,on="Hf",method="bca",n_boot=40,random_state=s,alpha_ci=al),"hf":lambda:m.cb(q,on="hf",method="bootstrap",n_boot=40,random_state=s,bound="upper"),"p0 bca":lambda:m.param_cb(k[0],method="bca",n_boot=40,random_state=s),"p1":lambda:m.param_cb(k[1],method="bootstrap",n_boot=40,random_state=s),"q":lambda:m.quantile_cb([.1,.5],method="bca",n_boot=40,random_state=s),"mean":lambda:m.mean_cb(method="bca",n_boot=40,random_state=s),"q rng":lambda:m.quantile_cb(.1,method="bootstrap",n_boot=30,random_state=g)}.items(): out[nm]=heard(f)
    out["rng after"]=(g.random(2),[]); return out
def same(a,b):
    if isinstance(a,str) or isinstance(b,str): return a==b if type(a)==type(b) else False
    if isinstance(a,tuple): return a[1]==b[1] and same(a[0],b[0])
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape: return False
    ok=np.isfinite(a)&np.isfinite(b)
    if ok.any(): W[0]=max(W[0],float(np.max(np.abs(a-b)[ok]/np.maximum(np.abs(b)[ok],1e-300))))
    return np.allclose(a,b,rtol=1e-8,atol=0,equal_nan=True)
for s in range(part,10**7,4):
    if time.time()>end: break
    r=np.random.default_rng([145,s]); nm=("Weibull","Gumbel","GumbelLEV","Gompertz")[(s//4)%4]; n=int(r.choice([2,3,4,6,12,30,80])); U=float(10.**r.choice([0,0,0,-9,9,-150,150])); x=10*r.weibull(r.choice([.3,1.5,8]),n); kind=int(r.integers(5))
    if kind==0: x=np.round(x,0)+1
    if kind==1: x=5+x*1e-7
    if kind==2: x[:n//2]=x[0]
    c=(r.random(n)<r.choice([0,.3,.8])).astype(int); c[0]=0; tl=np.where(r.random(n)<r.choice([0,0,.5,1]),x*r.random(n),0.); cnt=r.integers(1,4,n) if r.random()<.3 else np.ones(n,int)
    if r.random()<.1: x=np.r_[0.,x]; c=np.r_[1,c]; tl=np.r_[0.,tl]; cnt=np.r_[1,cnt]
    if nm in("Gumbel","GumbelLEV"): x=x-r.choice([0,20,1e6]); tl=np.where(tl>0,x-r.random(len(x))*5,-np.inf)
    x=x*U; tl=tl*U; kw=dict(c=c,n=cnt)
    if nm=="GumbelLEV": x=-x; kw["c"]=-c; tr=-tl; kw.update(tr=tr) if np.isfinite(tr).any() else 0
    elif np.any(tl>0) or (nm=="Gumbel" and np.isfinite(tl).any()): kw["tl"]=tl
    m,w=heard(lambda:getattr(sp,nm).fit(x,**kw))
    if isinstance(m,str): C["fit refused"]+=1; continue
    R=[]; al=[.05,.2,.01][s%3]
    for i,h in enumerate((on,lambda *a:None)):
        B._solved_together=h; used[0]=0; t=time.time(); mm=copy.deepcopy(m); R.append(ways(mm,s%7,al,np.random.default_rng(s))); T[i]+=time.time()-t; 
        if i==0: u=used[0]>0
    C["samples, "+("together" if u else "one by one")+" "+nm]+=1; C["label "+m.maximum]+=u
    for k in R[0]:
        v=same(R[0][k][0],R[1][k][0]); q=R[0][k][1]==R[1][k][1]; C["same" if v and q else "DIFFERS"]+=1
        if not v: print(s,nm,"n",n,"U",U,"kind",kind,k,str(R[0][k][0])[:260].replace("\n"," "),"| one by one",str(R[1][k][0])[:260].replace("\n"," "),flush=True)
        if not q: print(s,nm,"n",n,"U",U,"kind",kind,k,"SAID",[i for i in R[0][k][1] if i not in R[1][k][1]][:1],"| one by one",[i for i in R[1][k][1] if i not in R[0][k][1]][:1],flush=True)
print("greatest relative difference %.1e"%W[0],"seconds",T); [print("  ",a,b) for a,b in sorted(C.items())]

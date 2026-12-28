"""Solved bounds beside the searches'. SECONDS PART; seeds 20261228, 2521, 9, PART, k"""
import sys,time,warnings,collections,numpy as np,surpyval as sp
from surpyval.univariate import _direct_lr as D; from surpyval.univariate.regression._likelihood_ratio import lr_search
from surpyval import life_models as lm
secs,part=float(sys.argv[1]),int(sys.argv[2]); I=np.inf; print(sp.__file__)
F={}
for d in("Weibull","Exponential","Rayleigh","LogNormal","LogLogistic","Gumbel","Logistic","Normal","GumbelLEV"):
    q=getattr(sp,d)
    for w,mk in(("PH",sp.PH),("AFT",sp.AFT),("PO",sp.PO)):
        if (w=="PH" and d in("Weibull","Exponential","Rayleigh","Gumbel")) or (w=="AFT" and d in("Weibull","Exponential","Rayleigh","LogNormal","LogLogistic")) or(w=="PO" and d in("LogLogistic","Logistic")): F[d+w]=mk(q)
    F["Dist"+d]=sp.Distributional
for l in("Power","Eyring","InversePower","Linear","Exponential"):
    if hasattr(lm,l): F["ALExp"+l]=sp.AcceleratedLife(sp.Exponential,getattr(lm,l)); F["ALWei"+l]=sp.AcceleratedLife(sp.Weibull,getattr(lm,l))
C=collections.Counter(); bad=[]; T=[0,0.,0.]; end=time.time()+secs; k=0; ks=list(F)
def run(f):
    with warnings.catch_warnings(record=True) as Q:
        warnings.simplefilter("always"); s=time.perf_counter()
        try: v=np.ravel(np.asarray(f(),float))
        except Exception as e: v=type(e).__name__+": "+str(e)[:90]
        return v,sorted({str(q.message)[:70] for q in Q}),time.perf_counter()-s
while time.time()<end:
    k+=1; r=np.random.default_rng([20261228,2521,9,part,k]); name=ks[int(r.integers(len(ks)))]; al=name.startswith("AL"); p=1 if al else int(r.integers(1,4)); n=int(r.integers(6,45))
    uz=float(r.choice([1,1,1,1e4,1e-4])); far=float(r.choice([0,0,0,50.])); Z=np.column_stack([r.choice([1.,1.5,2.5],n) if j%2==0 else r.normal(size=n) for j in range(p)]); 
    u=float(r.choice([1,1,1e4,1e-4])); x=5*np.exp(r.gumbel(size=n)*-.4)/Z[:,0]**.5
    if any(s in name for s in("Gumbel","Normal","Logistic")) and not "Log" in name: x=x-3
    if r.random()<.4: x=np.round(x,1); 
    x=np.where((x==0),.05,x); mode=r.choice(["plain","right","all","norow"],p=[.2,.35,.35,.1]); c=np.zeros(n,int); X=np.column_stack([x,x])
    if mode=="right": e=np.quantile(x,r.choice([.3,.6,.9])); c=(x>e)*1; X=np.minimum(X,e)
    if mode=="all": c=r.choice([-1,0,1,2],n,p=[.15,.45,.25,.15])
    if mode=="norow": c=r.choice([-1,1],n)
    X[c==2]+=[-.02,.7]; X=X*u; Zz=Z*uz+far*uz
    if p==3 and r.random()<.4: Zz[:,2]=2*Zz[:,0]
    if al: Zz=Z
    kw=dict(Z=Zz,c=c)
    if r.random()<.4: kw["n"]=r.integers(1,5,n)
    if r.random()<.1 and mode in("plain","right"): kw["tl"]=np.where(r.random(n)<.5,X[:,0]-abs(X[:,0])*.3-.1*u,-I if x.min()<0 else 0.)
    ft=F[name]
    if name.startswith("Dist"):
        d=getattr(sp,name[4:]); pn=d.parameter_names; cov={pn[0]:list(range(p))}; 
        if len(pn)>1 and r.random()<.2: cov[pn[1]]=[0]
        ft=sp.Distributional(d,covariates=cov)
    try:
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); M=ft.fit(X,**kw)
    except Exception as e: C["fit "+type(e).__name__]+=1; continue
    fixed={}
    if r.random()<.65:
        nm=[q for q in M.parameter_names if q!=getattr(M,"life_parameter",None)]
        for q in r.permutation(nm)[:int(r.integers(1,len(nm)+1))]:
            v=float(dict(zip(M.parameter_names,M.params))[q])*float(r.choice([1,1.1,.8,1.5]))
            if r.random()<.15 and "coef" in q or not np.isfinite(v): v=0.
            fixed[str(q)]=v
        try:
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); M=ft.fit(X,fixed=fixed,**kw)
        except Exception as e: C["fixed fit "+type(e).__name__]+=1; continue
    a=float(r.choice([.5,.1,.05,.01,1e-3])); z=Zz[int(r.integers(n))][None]
    if r.random()<.25 and not al: z=z*3
    b=str(r.choice(["two-sided","two-sided","lower","upper"])); t=np.quantile(X[:,0],[.2,.9]).tolist()
    A=dict(sf=lambda:M.cb(t,z,on="sf",alpha_ci=a,bound=b,method="lr"),Hf=lambda:M.cb(t[:1],z,on="Hf",alpha_ci=a,bound=b,method="lr"),q=lambda:M.quantile_cb([.05,.6],z,alpha_ci=a,bound=b,method="lr"))
    for q in M.parameter_names:
        if q!=getattr(M,"life_parameter",None): A[q]=lambda q=q:M.param_cb(q,alpha_ci=a,bound=b,method="lr")
    try:
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); so=lr_search(M,True).solved() is not None
    except Exception as e: so=type(e).__name__
    C["solved",so,"tl" if "tl" in kw else "","held" if fixed else ""]+=1
    if so is not True: continue
    C["law "+name]+=1; keep=D._LEAST_CRIT; old=M
    import copy
    for q,f in A.items():
        g=run(f); 
        try:
            D._LEAST_CRIT=np.inf
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); M=ft.fit(X,**kw,**(dict(fixed=fixed) if fixed else {}))
            h=run(f)
        finally: D._LEAST_CRIT=keep; M=old
        T[0]+=1; T[1]+=g[2]; T[2]+=h[2]
        if isinstance(g[0],str) or isinstance(h[0],str):
            ok=isinstance(g[0],str) and isinstance(h[0],str) and g[0]==h[0]; C["refusal",ok]+=1
            if not ok: bad.append((k,name,q,g[:2],h[:2],fixed))
            continue
        with np.errstate(all="ignore"): d=np.where((g[0]==h[0])|(np.isnan(g[0])&np.isnan(h[0])),0,np.abs(g[0]-h[0])/np.maximum(np.abs(h[0]),1e-300)); m=float(np.max(np.where(np.isnan(d),9e9,d)))
        C["<1e-6" if m<1e-6 else "<1e-4" if m<1e-4 else "MORE"]+=1
        if m>=1e-4: bad.append((k,name,n,p,mode,"a",a,b,q,"solved",g[0].tolist(),"search",h[0].tolist(),"fixed",fixed,"at",dict(zip(old.parameter_names,np.round(old.params,6))),g[1],h[1],"uz",uz,far,"u",u))
        if g[1]!=h[1]: C["warnings differ"]+=1; C["W",tuple(set(g[1])-set(h[1])),"| only search:",tuple(set(h[1])-set(g[1]))]+=1
print(k,"asked",T[0],"solved s",round(T[1],1),"search s",round(T[2],1)); [print("  ",*z) for z in sorted(C.items(),key=str)]; print(len(bad)); [print(str(z)[:900]) for z in bad[:30]]

import sys,warnings,traceback,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); from scipy.optimize import minimize; from scipy.stats import chi2
L=("Weibull","LogNormal","LogLogistic","Exponential","Gamma","Rayleigh","Gompertz")
def data(part,k):
        r=np.random.default_rng([20261228,2526,part,k]); d=L[int(r.integers(len(L)))]; n=int(r.integers(10,40)); p=int(r.integers(1,3)); Z=np.column_stack([r.integers(0,2,n) if j else r.normal(size=n) for j in range(p)]).astype(float)
        x=10*r.weibull(r.choice([1.2,2,3]),n)*np.exp(.3*Z[:,0]); h=np.quantile(x,r.choice([.85,1.])); c=(x>h)*1; x=np.minimum(x,h)
        if r.random()<.3: c=np.where((c==0)&(r.random(n)<.25),-1,c)
        uz,off,ut=float(r.choice([1,1,1e4,1e-4])),float(r.choice([0,0,30])),float(r.choice([1,1,1e5,1e-5])); kw=dict(Z=(Z+off)*uz,c=c)
        if r.random()<.3 and not (c==-1).any(): kw["tl"]=np.where(r.random(n)<.5,x*.5*r.random(n),0)*ut
        if r.random()<.3: kw["n"]=r.integers(1,4,n)
        pn=getattr(sp,d).parameter_names; cv=[None,{"theta":list(range(p))},{pn[0]:list(range(p))}][int(r.integers(3))]; a=float(r.choice([.3,.05,.01]))
        return d,x*ut,kw,cv,a
if sys.argv[1]=="err":
    d,x,kw,cv,a=data(1,6); M=sp.PromotionTimeCure(getattr(sp,d),covariates=cv).fit(x,**kw); print(d,dict(zip(M.parameter_names,M.params)),a,{q:np.asarray(v).round(3).tolist() for q,v in kw.items()},x.round(3).tolist())
    try: print(M.param_cb("theta_coef_0",alpha_ci=a,method="lr"))
    except Exception: traceback.print_exc()
    sys.exit()
# own likelihood of the promotion-time cure: S=exp(-theta F0), latencies written here
from scipy.special import gammainc,gammaln,ndtr
def lat(d,t,a,b):
    if d=="Gamma": return gammainc(a,b*t),a*np.log(b)+(a-1)*np.log(t)-b*t-gammaln(a)
    if d=="LogNormal": z=(np.log(t)-a)/b; return ndtr(z),-.5*z*z-np.log(b*t)-.5*np.log(2*np.pi)
    if d=="LogLogistic": u=(t/a)**b; return u/(1+u),np.log(b/a)+(b-1)*np.log(t/a)-2*np.log1p(u)
    if d=="Weibull": u=(t/a)**b; return -np.expm1(-u),np.log(b/a)+(b-1)*np.log(t/a)-u
def check(part,k,name,vals):
    d,x,kw,cv,a=data(part,k); D=getattr(sp,d); M=sp.PromotionTimeCure(D,covariates=cv).fit(x,**kw); nm=list(M.parameter_names); Z=kw["Z"]; c=kw["c"]; n=kw.get("n",np.ones(len(x))); tl=kw.get("tl"); s=Z.std(0); m=Z.mean(0); col=list(cv.values())[0] if cv else list(range(Z.shape[1])); onlat=bool(cv) and "theta" not in cv
    lg=[d!="LogNormal",True]
    def nll(q,g):  # q: first at the mean covariates (log or not), log second, log theta at mean; g in natural units
        lin=(Z[:,col]-m[col])@g; f=np.exp(q[0]+(lin if onlat else 0)) if lg[0] else q[0]+(lin if onlat else 0); se=np.exp(q[1]); th=np.exp(q[2]+(0 if onlat else lin))
        with np.errstate(all="ignore"):
            F,lf=lat(d,x,f,se); v=np.where(c==0,np.log(th)+lf-th*F,np.where(c==1,-th*F,np.log(-np.expm1(-th*F))))
            if tl is not None: v=v+np.where(tl>0,th*lat(d,np.where(tl>0,tl,1),f,se)[0],0)
        r=-np.sum(n*v); return r if np.isfinite(r) else 1e12
    j=nm.index(name); p=M.params; al=np.array([p[nm.index(f"{(pn_)}_coef_{i}")] for i in col] if (pn_:=("theta" if not onlat else nm[0])) else []); 
    q0=[np.log(p[0]) if lg[0] else p[0],np.log(p[1]),np.log(p[2])]; shift=float(m[col]@al); q0[0 if onlat else 2]+=shift
    print(part,k,d,name,"a",a,"own at the fit",nll(q0,al)-M.neg_ll(),"theta",p[2]); crit=chi2.ppf(1-a,1); rr=np.random.default_rng(1)
    def prof(val):
        best=9e9
        for st in range(14):
            thm=[1.,2.5,5,9,20,60][st%6]; g=al+rr.normal(size=len(al))/s[col]*.3*(st>5); q=np.array(q0); 
            if thm<20: q[2]=thm
            q[0]+=(rr.normal()*.7)+(0.8*0); q[1]+=rr.normal()*.5
            v0=np.r_[q,g*s[col]]
            if name.endswith(tuple(f"coef_{i}" for i in col)): J=3+col.index(int(name[-1])); fix=val*s[int(name[-1])]
            else: J=None
            def full(w):
                w=np.array(w); 
                if J is not None: w=np.insert(w,J,fix)
                elif j==1: w=np.insert(w,1,np.log(val))
                else: # first at Z=0: value - shift
                    g_=w[2:]/s[col]; w=np.insert(w,0,(np.log(val) if lg[0] else val)+(m[col]@g_ if onlat else 0))
                return w
            w0=np.delete(v0,J if J is not None else j); f=lambda w:nll(full(w)[:3],full(w)[3:]/s[col])
            for _ in range(3): o=minimize(f,w0,method="Nelder-Mead",options=dict(maxiter=4000,maxfev=6000,xatol=1e-9,fatol=1e-10,adaptive=True)); w0=o.x
            if o.fun<best: best=o.fun; at=full(o.x)
        return 2*(best-M.neg_ll()),at.round(3).tolist()
    for v in vals: print("   ",v,"deviance",prof(v),"crit",round(crit,4),flush=True)
check(0,3,"alpha",[3.707386861,4.5,20.]); check(1,4,"mu_coef_0",[8.86348449e-5,1.5e-4,1e-3]); check(1,3,"mu_coef_0",[-13351.595,-2e4,-1e5]); check(0,13,"beta",[4.6777,6.333529536]); check(0,13,"alpha_coef_0",[-.0470012,-.03172269]); check(1,8-0,"x",[]) if 0 else None; check(1,4,"mu_coef_1",[1.0954725e-4,1.6150329e-4]); check(0,11,"beta",[3.6209,3.89059358])

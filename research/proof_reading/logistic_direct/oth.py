import numpy as np,surpyval as sp,warnings,time,json,sys,pickle; warnings.simplefilter("ignore"); new="x1" in sp.__file__; print(sp.__file__)
r=np.random.default_rng(6); I=np.inf; N=80; e=np.log(1/r.random(N)-1); x=np.exp(2+.5*e); c=(r.random(N)<.25)*1; res={}; f=sys.argv[1]; old=pickle.load(open(f,"rb")) if new else {}
def go(l,fn):
    t=time.perf_counter()
    try: v=fn()
    except Exception as E: v=type(E).__name__+": "+str(E)[:120]
    t=time.perf_counter()-t; res[l]=v
    if not new: return
    o=old.get(l)
    def flat(z):
        if isinstance(z,(list,tuple)): return [q for y in z for q in flat(y)]
        if isinstance(z,np.ndarray): return z.astype(float).ravel().tolist()
        return [z]
    p,q=flat(v),flat(o); 
    if len(p)!=len(q): print(f"{l:30s} DIFFERENT",str(v)[:150],"|",str(o)[:150]); return
    m=0.; w=[]
    for a,b in zip(p,q):
        if isinstance(a,(int,float,np.floating)) and isinstance(b,(int,float,np.floating)):
            if not(a==b or (np.isnan(a) and np.isnan(b))): m=max(m,abs(a-b)/max(abs(a),abs(b),1e-12))
        elif a!=b: w.append((a,b))
    print(f"{l:30s} largest rel. difference {m:.1e}",w,round(t,2),"s")
def one(F,*a,**k): m=F.fit(*a,**k); return m.optimizer,str(m.maximum),m.params,float(m.neg_ll())
for n in("Logistic","LogLogistic"):
    F=getattr(sp,n); pre=n+" "
    go(pre+"plain",lambda:one(F,x,c=c)); go(pre+"tl",lambda:one(F,x,c=c,tl=x*.5)); go(pre+"tr",lambda:one(F,x,tr=x*4)); go(pre+"weights",lambda:one(F,x,c=c,w=r.gamma(2,1,N)*0+np.arange(1,N+1)));go(pre+"equal w",lambda:one(F,x,c=c,w=np.full(N,3.)))
    go(pre+"offset",lambda:one(F,x+20,c=c,offset=True)); go(pre+"lfp",lambda:one(F,x,c=c,lfp=True)); go(pre+"fixed",lambda:one(F,x,c=c,fixed={list(F.param_map)[0]:7.})); go(pre+"init",lambda:one(F,x,c=c,init=[5.,2.]))
    for h in("MPS","MOM","MPP","MSE"): go(pre+h,lambda:one(F,x,how=h))
    m=F.fit(x,c=c)
    go(pre+"wald",lambda:[m.cb([4.,9.]),m.param_cb(list(F.param_map)[0]),m.quantile_cb(.1),m.mean_cb() if n=="Logistic" else 0]); go(pre+"lr",lambda:[m.cb([4.,9.],method="lr"),m.param_cb(list(F.param_map)[1],method="lr"),m.quantile_cb(.1,method="lr")])
    go(pre+"bootstrap",lambda:m.cb([4.,9.],method="bootstrap",n_boot=200,random_state=1)); go(pre+"saved",lambda:[(q:=sp.from_dict(json.loads(json.dumps(m.to_dict())))).params,q.covariance(),q.cb([4.])]); go(pre+"rescaled",lambda:[m.rescale_time(24.).params,m.rescale_time(24.).covariance()])
    go(pre+"check",lambda:[m.maximum_check().status,float(m.maximum_check().gap or 0)<1e-6]); go(pre+"solution",lambda:[str(getattr(m.solution,"exists",None)),int(m.solution.count_optima().count) if hasattr(m.solution.count_optima(),"count") and not callable(m.solution.count_optima().count) else str(m.solution.count_optima())[:60]])
    go(pre+"aic",lambda:[m.aic(),m.bic()]); go(pre+"fitting_info",lambda:sorted(m.fitting_info)); go(pre+"res",lambda:np.asarray(m.res.x))
    class U(type(F)): pass
    go(pre+"user class",lambda:one(U("U"),x,c=c)); 
    two=np.r_[np.exp(1+.2*e),np.exp(3+.2*e[::-1])]
    go(pre+"mixture",lambda:(lambda M:(np.sort(np.ravel(M.params)),float(M.neg_ll())))(sp.MixtureModel(F,m=2).fit(two)))
    go(pre+"mixture cens",lambda:(lambda M:(np.sort(np.ravel(M.params)),float(M.neg_ll())))(sp.MixtureModel(F,m=2).fit(two,c=np.r_[np.zeros(N),c])))
    go(pre+"risks",lambda:[q.params for q in sp.ParametricCompetingRisks.fit(x,e=[None if a else int(1+(i%2)) for i,a in enumerate(c)],c=c,dist=F).models.values()])
go("LogLogistic zeros",lambda:one(sp.LogLogistic,np.r_[x,0,0,0],c=np.r_[c,0,0,0],zi=True)); go("zeros lfp",lambda:one(sp.LogLogistic,np.r_[x,0,0,0],c=np.r_[c,0,0,0],zi=True,lfp=True))
go("fit_best",lambda:(lambda b:(b.dist.name,b.params) if hasattr(b,"dist") else str(b)[:300])(sp.fit_best(x,c=c)))
Z=np.column_stack([r.normal(size=N),(np.arange(N)%2)*1.])
for G in("LogisticAFT","LogLogisticPH","LogisticPH","LogisticPO","LogLogisticAFT","LogLogisticPO","LogLogisticAH","LogLogisticDistributional","LogisticDistributional","LogLogisticMixtureCure"):
    if hasattr(sp,G): go(G,lambda:(lambda M:(str(M.maximum),np.asarray(M.params),float(M.neg_ll())))(getattr(sp,G).fit(x,Z,c=c)))
try: go("equivalent time",lambda:(lambda M:(np.asarray(M.params,float),float(M.neg_ll())))(sp.EquivalentTime(sp.LogLogistic).fit(x,Z[:,:1],c=c)))
except AttributeError as E: print(str(E)[:80])
q=np.random.default_rng(1); y=np.exp(2+.5*np.log(1/q.random(100000)-1)); 
for n in("Logistic","LogLogistic"):
    for cc in(None,(q.random(100000)<.3)*1): 
        t=time.perf_counter(); m=getattr(sp,n).fit(y,c=cc); print("100,000",n,m.optimizer,round(time.perf_counter()-t,2),"s")
if not new: pickle.dump(res,open(f,"wb"))

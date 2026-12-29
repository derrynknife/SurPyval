# the same data with the largest age in [1, 2) and 2^-20 of it: bounds and every number in every warning. seeds first
import sys,re,time,signal,warnings,collections,numpy as np,surpyval as sp; print(sp.__file__,flush=True)
class Late(BaseException): pass
def late(*a): raise Late
signal.signal(signal.SIGALRM,late); NUM=r"(?<![\w#])[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?"; U=2.**-20
L=[("Beta4",{}),("Normal",dict(tr=1)),("Beta4",dict(fa=1)),("Weibull",dict(offset=1)),("Uniform",{}),("LogNormal",dict(offset=1)),("Normal",dict(lfp=1)),("Weibull",dict(offset=1,lfp=1)),("Logistic",dict(tl=1)),("Exponential",dict(offset=1)),("Gamma",dict(offset=1)),("Gumbel",dict(tl=1,tr=1)),("Beta4",dict(fb=1)),("LogLogistic",dict(offset=1)),("Rayleigh",{}),("GumbelLEV",dict(tr=1)),("Weibull",dict(offset=1,tr=1)),("Exponential",dict(tr=1)),("Normal",dict(fix=1)),("InverseGaussian",dict(offset=1)),("Weibull",dict(tr=1))]
import pickle; SV={}; C=collections.Counter(); same=collections.Counter(); ex={}; end=time.time()+float(sys.argv[1])
def told(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=np.ravel(np.asarray(f(),float))
        except Exception as e: v=type(e).__name__+": "+str(e)
    return v,[str(i.message) for i in w],{i.filename for i in w}
for s in range(int(sys.argv[2]),10**6,int(sys.argv[3])):
    if time.time()>end: break
    r=np.random.default_rng([154,s]); nm,o=L[(s//int(sys.argv[3]))%len(L)]; n=int(r.choice([4,6,10,25])); x=(.2+r.weibull(r.choice([.8,2.]),n)); x=.3+r.beta(2.5,3,n) if nm in('Beta4',) else x; x=np.round(x*2.**(-np.floor(np.log2(x.max())))*65536)/65536; c=(r.random(n)<.25).astype(int)*(nm not in("Uniform","Beta4")); c[0]=0; al=float(r.choice([.01,.05,.2,.4])); bd=("two-sided","lower","upper")[int(r.choice([0,0,1,2]))]; t=np.sort(r.choice(x,2,replace=False))*[1,.98]
    def make(u):
        kw=dict(c=c)
        for k in("offset","lfp"):
            if o.get(k): kw[k]=True
        if o.get("tr"): kw["tr"]=(x.max()+.0625)*u
        if o.get("tl"): kw["tl"]=(x.min()-.0625)*u
        if o.get("fix"): kw["fixed"]={"sigma":.375*u}
        if o.get("fa"): kw["fixed"]={"a":(x.min()-.125)*u}
        if o.get("fb"): kw["fixed"]={"b":(x.max()+.125)*u}
        return getattr(sp,nm).fit(x*u,**kw)
    signal.alarm(100)
    try:
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); a,b=make(1.),make(U)
        q=[*a.parameter_names,*(["gamma"] if o.get("offset") else [])]; R=[]
        for m,u in((a,1.),(b,U)):
            k=dict(method="lr",alpha_ci=al,bound=bd); d={("param",p):told(lambda:m.param_cb(p,**k)) for p in q}
            d["qf"]=told(lambda:m.quantile_cb([.1,.9],**k)); d["mean"]=told(lambda:m.mean_cb(**k)); d["mrl"]=told(lambda:m.mrl_cb(t[:1]*u,**k)); d["rmst"]=told(lambda:m.rmst_cb(t[1]*u,**k))
            for on in("sf","hf","df"): d[on]=told(lambda:m.cb(t*u,on=on,**k))
            R.append(d)
    except Late: C["cut at 100 s"]+=1; continue
    except Exception as e: C["fit "+type(e).__name__]+=1; continue
    finally: signal.alarm(0)
    SV[s]={str(k):(R[1][k][0] if isinstance(R[1][k][0],str) else R[1][k][0].tobytes(),len(R[1][k][1]),R[1][k][2]=={__file__} or not R[1][k][1]) for k in R[1]}; pickle.dump(SV,open(sys.argv[4],'wb'))
    for k in R[0]:
        (v,w,f),(z,y,g)=R[0][k],R[1][k]
        if isinstance(v,str) or isinstance(z,str): C['refusals']+=1; C['refused on one side only']+=isinstance(v,str)!=isinstance(z,str); continue
        if len(w)!=len(y) or any(re.sub(NUM,"#",p)!=re.sub(NUM,"#",q) for p,q in zip(w,y)): C["other words"]+=bool(w or y); ex.setdefault("other words",[]).append((s,nm,o,k,w[:2],y[:2])); continue
        for p,q_ in zip(w,y):
            C["warnings compared"]+=1; key=re.sub(NUM,"#",p)
            for m1,m2 in zip(re.finditer(NUM,p),re.finditer(NUM,q_)):
                A,B=float(m1.group()),float(m2.group()); ctx=p[max(0,m1.start()-45):m1.end()+12].replace("\n"," "); ctx=re.sub(NUM,"#",ctx)
                near=lambda e: abs(B-e)<=2e-3*abs(e)
                if A==B and A!=0: same[ctx]+=1
                elif A==B: C["zeros"]+=1
                elif near(A*U): C["scaled as a time"]+=1; 
                elif near(A/U): C["scaled as a rate"]+=1
                elif abs(B-A-np.log(U))<1e-3*max(1,abs(A)): C["moved as the log of a time"]+=1
                elif near(A): C["same but for digits"]+=1; same[ctx]+=1
                else: C["OTHER NUMBER"]+=1; ex.setdefault("OTHER NUMBER",[]).append((s,nm,o,k,A,B,ctx))
for k,v in sorted(C.items()): print(k,v)
print("-- unchanged numbers, by their words"); [print("  ",v,k) for k,v in same.most_common(60)]
for k in ex: print("--",k,len(ex[k])); [print("  ",str(e)[:700]) for e in ex[k][:9]]

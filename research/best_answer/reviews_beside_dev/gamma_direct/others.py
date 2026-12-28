"""Other models that hold a Gamma, starts, users' laws, saved models, bounds: one line each, digits in hex for a comparison of trees."""
import warnings,time,sys,numpy as np,surpyval as sp,json
H=lambda v:[float(a).hex()[:14] for a in np.ravel(np.asarray(v,float))]
def say(t,f):
    a=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:160]
    print(t,"|",v,"|",sorted({str(q.message)[:120] for q in w}),flush=True); print(t,round(time.time()-a,2),file=sys.stderr)
r=np.random.default_rng([281228,4]); x=r.gamma(2.5,4,60); c=(r.uniform(size=60)<.3)*1; Z=r.normal(size=(60,2)); y=x*np.exp(-.3*Z[:,0]); n=r.integers(1,4,60)
S=lambda m:(H(m.params),getattr(m,"maximum",None),getattr(m,"optimizer",None))
for nm in("GammaPH","GammaAFT","GammaPO","GammaAH"):
    if hasattr(sp,nm): say(nm,lambda:S(getattr(sp,nm).fit(y,Z=Z,c=c)))
for f in("AFT","PH","PO"):
    if hasattr(sp,f): say(f+"(Gamma)",lambda:S(getattr(sp,f)(sp.Gamma).fit(y,Z=Z,c=c)))
for D in("ExpoWeibull","GeneralizedGamma","GeneralizedGammaLog","BetaPrime","LogGamma","InverseGamma","Beta"):
    if hasattr(sp,D): say(D,lambda:S(getattr(sp,D).fit(x if D!="Beta" else x/50,c=c)))
say("mixture",lambda:S(sp.MixtureModel.fit(np.r_[x,x+60],dist=sp.Gamma,m=2)))
say("tl",lambda:S(sp.Gamma.fit(x,c=c,tl=x*.3))); say("lfp",lambda:S(sp.Gamma.fit(x,c=c,lfp=True))); say("offset",lambda:S(sp.Gamma.fit(x+5,c=c,offset=True)))
say("zi",lambda:S(sp.Gamma.fit(np.r_[0,0,x],c=np.r_[0,0,c],zi=True))); say("fixed",lambda:S(sp.Gamma.fit(x,c=c,fixed={"alpha":2.})))
for how in("MPS","MOM","MSE","MPP"): say(how,lambda:S(sp.Gamma.fit(x,how=how)))
say("w",lambda:S(sp.Gamma.fit(x,c=c,w=r.uniform(.5,2,60)))); 
for i,w in enumerate((None,np.full(60,2.5))):
    def every():
        m=sp.Gamma.fit(x,c=c,n=n,w=w); q=sp.from_dict(json.loads(json.dumps(m.to_dict()))); out=[S(m),S(q),m.maximum_gap==q.maximum_gap,getattr(m,"maximum_theorem",None)==getattr(q,"maximum_theorem",None)]
        for k in("sf","Hf"): out.append(np.round(m.cb([5.,30.],on=k),4).tolist())
        for a in("param_cb",): out+= [np.round(m.param_cb("alpha"),4).tolist(),np.round(m.param_cb("beta",method="likelihood") if i==0 else 0,4).tolist()]
        out.append(np.round(m.cb([5.,30.],method="likelihood"),4).tolist() if i==0 else 0); return out
    say("bounds %d"%i,every)
say("boot",lambda:np.round(sp.Gamma.fit(x,c=c).cb([5.,30.],method="bootstrap",n_boot=80,random_state=1),7).tolist())
say("comp",lambda:[S(k) for k in sp.ParametricCompetingRisks.fit(x,["a" if q else None for q in c==0],c=c,dist=sp.Gamma).models.values()])
t=np.tile(np.arange(1,6.),8); i=np.repeat(np.arange(8),5); yy=np.repeat(r.uniform(1,3,8),5)*t+r.normal(size=40)*.1
say("degr",lambda:(S((m:=sp.DegradationAnalysis.fit(t,yy,i,threshold=20,distribution=sp.Gamma)).life_model),np.round(m.cb([8.],method="bootstrap",n_boot=40,random_state=1),7).tolist()))
say("renewal",lambda:S(sp.GeneralizedRenewal.fit(np.cumsum(x[:30]),dist=sp.Gamma))); say("G1",lambda:S(sp.GeneralizedOneRenewal.fit(np.cumsum(x[:30]),dist=sp.Gamma)))
say("fit_best",lambda:S(sp.fit_best(x,c=c)))
class Mine(type(sp.Gamma)):
    def log_df(self,x,*p): return super().log_df(x,*p)
for nm in("Mine",):
    def own():
        try: M=Mine("Gamma")
        except TypeError: M=Mine()
        return S(M.fit(x,c=c))
    say("own",own)
def changed():
    G=type(sp.Gamma); old=sp.Gamma.log_df if "log_df" in dir(sp.Gamma) else None
    sp.Gamma.log_df=lambda x,*p:old(x,*p)*1.01
    try: return S(sp.Gamma.fit(x,c=c))
    finally: del sp.Gamma.log_df
say("changed",changed)
one=lambda v,k,**a:S(sp.Gamma.fit(np.array(v,float),c=k,**a))
for nm,v,k,a in(("same",[5]*4,[0]*4,{}),("same+later",[5,5,9],[0,0,1],{}),("same+later1",[5,5,5.0000001],[0,0,1],{}),("same+early",[5,5,3],[0,0,1],{}),("one",[5],[0],{}),("one+later",[5,8],[0,1],{}),("one+1000 later",[5,8],[0,1],dict(n=[1,1000])),("2 of 1e5",[5,9,10],[0,0,1],dict(n=[1,1,100000])),("2 of 1e6",[5,9,10],[0,0,1],dict(n=[1,1,10**6])),("2 of 1e9",[5,9,10],[0,0,1],dict(n=[1,1,10**9])),("none",[5,9],[1,1],{}),("early 1e6",[5,9,.001],[0,0,1],dict(n=[1,1,10**6])),("twin",[5,5*(1+1e-13),4],[0,0,1],{}),("twin12",[5,5*(1+1e-10)],[0,0],{}),("spread",[1e-200,1,1e200],[0,0,0],{}),("spreadc",[1e-200,1,1e200],[0,0,1],{}),("run0",[5,9,0],[0,0,1],{})): say(nm,lambda:one(v,k,**a))

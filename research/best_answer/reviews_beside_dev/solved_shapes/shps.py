import json,time,warnings,numpy as np,surpyval as sp; print(sp.__file__[:22]); INF=np.inf; EW,GG=sp.ExpoWeibull,sp.GeneralizedGamma
def say(l,f):
    t=time.time()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:200]
    print(f"{l} | {v} | {[str(q.message)[:260] for q in ws]} | {time.time()-t:.1f}s",flush=True)
S=lambda m:(m.params.tolist(),m.maximum,m.maximum_gap,float(-m.neg_ll()),m.optimizer); x=np.array([2,3,4,5,5.5,6,7,9,12,20,8,15.]); c=np.r_[np.zeros(10,int),1,1]
from surpyval.univariate.parametric._existence import theorem_of_fit as T
for nm,D in(("EW",EW),("GG",GG)):
    say(nm+" base",lambda:S(D.fit(x,c=c,solve=True))+(S(D.fit(x,c=c)),T(D.fit(x,c=c,solve=True)),T(D.fit(x,c=c))))
    for l,k in dict(tl0=dict(c=c,tl=0),tl=dict(c=c,tl=1.),tr=dict(c=c*0,tr=40.),trinf=dict(c=c,tr=INF),w=dict(c=c,w=np.linspace(1,2,12)),walike=dict(c=c,w=np.full(12,2.)),offset=dict(offset=True),lfp=dict(c=c,lfp=True),zi=dict(zi=True),hr=dict(hr=2.),fixed=dict(fixed={("mu" if nm=="EW" else "Q"):1.}),init=dict(c=c,init=[5,1.,1.]),MPS=dict(how="MPS"),MSE=dict(how="MSE"),MPP=dict(how="MPP")).items(): say(f"{nm} {l}",lambda:S(D.fit(x,**k,solve=True)))
    say(nm+" zeros zi",lambda:S(D.fit(np.r_[0,0,x],zi=True,solve=True))); say(nm+" few",lambda:S(D.fit([3,4,9.],solve=True))); say(nm+" two",lambda:S(D.fit([3,3,9.],solve=True))); say(nm+" same",lambda:S(D.fit([3,3,3.],solve=True))); say(nm+" running",lambda:S(D.fit([3,5,6.],c=[1,1,1],solve=True)))
    def every():
        m,s=D.fit(x,c=c,solve=True),D.fit(x,c=c); q=sp.from_dict(json.loads(json.dumps(m.to_dict()))); ch=m.maximum_check()
        return dict(cov=[np.asarray(m.covariance()).round(5).tolist(),np.asarray(s.covariance()).round(5).tolist()],cb=[a.cb([4.,15.]).round(5).tolist() for a in(m,s,q)],lr=[a.cb([4.,15.],method="lr").round(5).tolist() for a in(m,s)],pcb=[a.param_cb(D.param_names[0]).round(4).tolist() if hasattr(D,"param_names") else 0 for a in(m,s)],saved=(q.maximum,q.maximum_gap),check=(ch.status,ch.gap,ch.theorem),fi=str(m.fitting_info)[:80],res=str(m.res)[:80],aic=(m.aic(),s.aic()),opt=[o.params.tolist() for o in m.solution.optima])
    say(nm+" every",every); say(nm+" boot",lambda:np.allclose(D.fit(x,c=c,solve=True).cb([5.],method="bootstrap",n_boot=20,random_state=1),D.fit(x,c=c).cb([5.],method="bootstrap",n_boot=20,random_state=1),rtol=1e-4))
    old=D.log_df
    def ch():
        D.log_df=lambda x,*p:old(x,*p)*1.05
        try: return S(D.fit(x,c=c,solve=True)),S(D.fit(x,c=c))
        finally: del D.log_df
    say(nm+" changed",ch)
    r=np.random.default_rng(3)
    for N in(1000,10000,100000): y=r.weibull(1.5,N)*10; k=(r.uniform(size=N)<.3)*1; say(f"{nm} N={N}",lambda:S(D.fit(y,c=k,solve=True)))
    for f in(10**3,10**6,10**9): say(f"{nm} counts x{f}",lambda:S(D.fit(x,c=c,n=np.full(12,f),solve=True)))
    # bathtub mixtures: more peaks?
    for j in range(30):
        q=np.random.default_rng([281228,72,j]); m=int(q.integers(6,30)); y=np.where(q.uniform(size=m)<.4,q.weibull(q.uniform(.5,4),m)*q.uniform(.05,.5),q.weibull(q.uniform(2,30),m)*3)
        try:
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); M=D.fit(y,solve=True)
        except Exception as E: continue
        if len(M.solution.optima)>1: print(nm,"peaks",j,m,M.maximum,[(o.params.tolist(),o.below_best) for o in M.solution.optima],flush=True)

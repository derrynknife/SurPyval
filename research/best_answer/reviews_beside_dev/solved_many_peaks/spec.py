import json,sys,time,warnings,numpy as np,surpyval as sp; sys.path[:0]=["mp","research/best_answer/solved_many_peaks"]; from samples import THREE,scales; from ref import Curve,exact,level; from cases import case; INF=np.inf; print(sp.__file__[:22])
def K(rows): xl,xr,tl,tr,n=(np.array(v,float) for v in zip(*rows)); return dict(xl=xl,xr=xr,tl=tl,tr=tr,n=n.astype(int))
def say(l,f):
    t=time.time()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:330]
    print(f"{l} | {v} | {[str(q.message)[:230] for q in ws]} | {time.time()-t:.1f}s",flush=True)
S=lambda m:(m.params.tolist(),m.maximum,m.maximum_gap,float(-m.neg_ll()),m.optimizer)
W=sp.Weibull
for l,rows in(("three",THREE),("K3",scales(3,40,2000)),("K5",scales(5,40,5000)),("K7",scales(7,20,9000))):
    say(l,lambda:S(W.fit(**K(rows),solve=True))+(exact("Weibull",rows,*level("Weibull",W.fit(**K(rows),solve=True).params),30),"mine %.9f"%Curve("Weibull",rows).top(N=6000,lo=-7,hi=21)[0][0]))
# level peaks: data that mirror themselves in the shape are rare; one peak made level by a count, by hand in fractions of n (weights)
def two(a): return [(0,1,0,INF,900*1.),(1,INF,0,INF,100.)]+[(*q[:4],q[4]*(a if j<2 else 1)) for j,q in enumerate(scales(2,40,1000)[2:])]
def fw(rows,**k): d=K(rows); d.pop("n"); return W.fit(**d,w=[q[4] for q in rows],**k)
def gap2(a): T=Curve("Weibull",two(a)).top(N=8000,hi=14); return T
lo,hi=.2,5.
try:
    def df(a):
        T=gap2(a); T=sorted(T,key=lambda q:q[1]); return T[0][0]-T[-1][0],T
    fa=df(lo)[0]
    for _ in range(45):
        m=(lo*hi)**.5; g=df(m)[0]
        if (g>0)==(fa>0): lo=m
        else: hi=m
    print("level at a =",lo,df(lo)[0],[(float(q[0]),float(q[1])) for q in df(lo)[1]])
    def lv():
        m=fw(two(lo),solve=True); return S(m),[(o.params.tolist(),getattr(o,"below",None)) for o in getattr(m.solution,"optima",[])]
    say("level",lv)
except Exception as e: print("level",repr(e)[:200])
x=[4,7,9,12,15.]; c=[0,-1,0,0,0]; kw=dict(x=x,c=c,tr=20)
for l,f in dict(offset=lambda:W.fit(**kw,offset=True,solve=True),lfp=lambda:W.fit(x,c=[0,1,0,1,1],lfp=True,solve=True),zi=lambda:W.fit([0,0,4,7,9],zi=True,solve=True),zi2=lambda:W.fit([0,0,4,7,9],c=[0,0,0,-1,0],tr=20,zi=True,solve=True),hr=lambda:W.fit(**kw,hr=2.,solve=True),hr1=lambda:W.fit(**kw,hr=1.,solve=True),fixed=lambda:W.fit(**kw,fixed={"beta":2.},solve=True),fixed_plain=lambda:W.fit(x,fixed={"beta":2.},solve=True),plain=lambda:W.fit(x,solve=True),init=lambda:W.fit(**kw,init=[10,2.],solve=True),MPS=lambda:W.fit(x,how="MPS",solve=True),MPSw=lambda:W.fit(**kw,how="MPS",solve=True),MSE=lambda:W.fit(x,how="MSE",solve=True),MOM=lambda:W.fit(x,how="MOM",solve=True),MPP=lambda:W.fit(x,how="MPP",solve=True),MPPo=lambda:W.fit(x,how="MPP",offset=True,solve=True),start=lambda:W.fit([4,7,9,12.],tl=[4,0,0,0],tr=20,solve=True),end=lambda:W.fit([4,7,9,12.],tr=[20,20,20,12],solve=True),GEVend=lambda:sp.GumbelLEV.fit([4,7,9,12.],tl=-5,tr=[20,20,20,12],solve=True),one=lambda:W.fit([5.],solve=True),same=lambda:W.fit([5,5,5.],tr=9,solve=True),run=lambda:W.fit([5,6.],c=[1,1],solve=True),nanx=lambda:W.fit([5,np.nan],solve=True),string=lambda:W.fit(x,solve="yes")).items(): say("W "+l,lambda:S(f()))
for nm in("Normal","LogNormal","Gamma","Exponential","Rayleigh","LogLogistic","Logistic","Gompertz","Beta","Uniform","ExpoWeibull","GeneralizedGamma","InverseGaussian","BirnbaumSaunders","Poisson","Geometric","NegativeBinomial","Binomial","Bernoulli","DiscreteWeibull","LogGamma","Hypoexponential","FixedEventProbability","GompertzMakeham"):
    D=getattr(sp,nm,None)
    if D is None: continue
    y=np.array([.2,.3,.5,.6,.7]) if nm=="Beta" else np.array([2,3,3,5,7]) if nm in("Poisson","Geometric","NegativeBinomial","DiscreteWeibull") else np.array(x)
    say(nm+" plain",lambda:S(D.fit(y,solve=True))); say(nm+" window",lambda:S(D.fit(y,c=[0,-1,0,0,1],tr=[30.]*5 if nm!="Beta" else .95,solve=True)))
# saved, bounds, bootstrap, request
def every():
    m=W.fit(**K(THREE),solve=True); s=W.fit(**K(THREE)); q=sp.from_dict(json.loads(json.dumps(m.to_dict()))); return dict(p=[m.params.tolist(),s.params.tolist(),q.params.tolist()],mx=[m.maximum,s.maximum,q.maximum,q.maximum_gap],cov=[np.asarray(m.covariance()).tolist(),np.asarray(s.covariance()).tolist()],cb=[m.cb([5.,50.]).round(6).tolist(),s.cb([5.,50.]).round(6).tolist(),q.cb([5.,50.]).round(6).tolist()],lr=[m.cb([5.,50.],method="lr").round(6).tolist(),s.cb([5.,50.],method="lr").round(6).tolist()],aic=[m.aic(),s.aic()],exists=[m.maximum_exists,s.maximum_exists],check=str(m.maximum_check())[:300],opt=[o.params.tolist() for o in m.solution.optima],opts=[o.params.tolist() for o in s.solution.optima],res=str(m.res)[:200])
say("every",every); say("boot",lambda:W.fit(**kw,solve=True).cb([5.,12.],method="bootstrap",n_boot=30,random_state=1).round(5).tolist()==W.fit(**kw).cb([5.,12.],method="bootstrap",n_boot=30,random_state=1).round(5).tolist())
old=W.log_sf
def ch():
    W.log_sf=lambda x,*p:old(x,*p)*1.05
    try: m=W.fit(**kw,solve=True); s=W.fit(**kw); return S(m),S(s)
    finally: del W.log_sf
say("changed log_sf",ch); print(W.__dict__.get("log_sf"))
class Mine(type(W)): pass
say("Mine",lambda:S(Mine("Weibull").fit(**kw,solve=True)))
def ex(i):
    law,rows,_=case(i); D=getattr(sp,law); m,s=D.fit(**K(rows),solve=True),D.fit(**K(rows)); return m.maximum,m.maximum_exists,s.maximum,s.maximum_exists,str(s.maximum_check())[:160],str(m.maximum_check())[:160]
for i in(91,196,143,167): say("limit %d"%i,lambda:ex(i))
say("df",lambda:S(W.fit_from_df(__import__("pandas").DataFrame(dict(x=x,c=c)),x="x",c="c",solve=True)))
say("surv",lambda:S(W.fit_from_surpyval_data(sp.SurpyvalData(x,c,tr=20),solve=True)))

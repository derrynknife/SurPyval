"""What a model made of parts, a prior, a life at a level and the bounds by resampling say of parts fitted by each method; run with two versions and diff."""
import warnings,numpy as np,surpyval as sp
print(sp.__file__)
def say(t,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:200]
    print(t,"|",v,"|",[str(q.message)[:260] for q in w])
x=np.array([4,7,9,12,15,8.5,11,20,6.2,14])
for how in ("MLE","MPS","MOM","MSE","MPP"):
    for D in (sp.Weibull,sp.Gumbel,sp.Gamma,sp.LogNormal,sp.Uniform,sp.Exponential,sp.Normal):
        try: m=D.fit(x,how=how)
        except Exception as e: print(how,D.name,type(e).__name__); continue
        print(how,D.name,m.maximum,m.maximum_gap,end=" ")
        say("",lambda:np.round(m.cb([10.],method="bootstrap",n_boot=60,random_state=1),6).tolist() if D is not sp.Gamma else "")
e=["a","b"]*5
for how in ("MLE","MPS","MOM","MSE","MPP"):
    for d in ({"a":sp.Weibull,"b":sp.Weibull},{"a":sp.Weibull,"b":sp.Gamma},{"a":sp.Weibull,"b":sp.LogNormal}):
        def f():
            m=sp.ParametricCompetingRisks.fit(x,e,dist=d,how=how); r=sp.from_dict(m.to_dict())
            return m.maximum,m.maximum_gap,r.maximum,r.maximum_gap,[k.maximum for k in m.models.values()]
        say("CR "+how+" "+d["b"].name,f)
    say("prior "+how,lambda:type(sp.prior.from_model(sp.Weibull.fit(x,how=how))).__name__)
    rng=np.random.default_rng(3); t=np.tile(np.arange(1,6.),8); i=np.repeat(np.arange(8),5); y=np.repeat(rng.uniform(1,3,8),5)*t+rng.normal(size=40)*.1
    def g():
        m=sp.DegradationAnalysis.fit(t,y,i,threshold=20,distribution=sp.Weibull,how=how); return m.life_model.maximum,m.maximum if hasattr(m,"maximum") else None, np.round(m.cb([8.],method="bootstrap",n_boot=40,random_state=1),5).tolist()
    say("degr "+how,g)
def cop():
    U=np.c_[x,x[::-1]+np.arange(10)*.3]; a=sp.Weibull.fit(U[:,0],how="MPS"); b=sp.Weibull.fit(U[:,1],how="MPS")
    m=sp.Clayton.fit(U,margins=[a,b]); m2=sp.Clayton.fit(U,margins=[a,sp.Weibull]); return m.maximum,m.maximum_gap,m2.maximum,m2.maximum_gap
say("copula",cop)
say("fit_best",lambda:sp.fit_best(x,how="MPS").maximum if hasattr(sp,"fit_best") else None)
for D in (sp.Weibull,sp.LogNormal,sp.AFT(sp.LogLogistic)): pass

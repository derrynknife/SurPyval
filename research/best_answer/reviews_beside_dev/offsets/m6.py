import surpyval as sp,numpy as np,warnings,itertools
def go(t,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=(type(e).__name__,str(e)[:150])
    print(t,"|",v,"|",[str(q.message)[:130] for q in w])
r=np.random.default_rng(271226); x=np.round(r.weibull(1.6,30)*9+.1,2); e=np.array(["a","b"]*15,object); c=np.zeros(30,int); em=e.copy()
P=lambda m:(m.maximum,m.maximum_gap and float(f"{m.maximum_gap:.3g}"),m.maximum_exists if hasattr(m,"maximum_exists") else None,m.maximum_check().status,[k.maximum for k in m.models.values()]) if hasattr(m,"models") else (m.maximum,m.maximum_gap and float(f"{m.maximum_gap:.3g}"),m.maximum_exists,m.maximum_check().status,[float(v) for v in m.params],len(m.other_peaks))
for D in(sp.Weibull,sp.Exponential,sp.Rayleigh,sp.LogNormal,sp.Gamma,sp.Uniform,{"a":sp.Weibull,"b":sp.Exponential}):
    for how in("MLE","MPS","MOM","MSE"):
        go(f"CR {D if isinstance(D,dict) else D.name} {how}",lambda:P(sp.ParametricCompetingRisks.fit(x,e,dist=D,how=how)))
        def s():
            m=sp.ParametricCompetingRisks.fit(x,e,dist=D,how=how); q=sp.from_dict(m.to_dict()); return P(q)==P(m),P(q)[:4]
        go("   saved",s)
    def j():
        X=[[v,v*1.3] if i%4==0 else v for i,v in enumerate(x)]; return P(sp.ParametricCompetingRisks.fit(X,e,c=[2 if i%4==0 else 0 for i in range(30)],dist=D))
    go("  joint, ranges",j)
    go("  joint, left",lambda:P(sp.ParametricCompetingRisks.fit(x,e,c=[-1 if i%5==0 else 0 for i in range(30)],dist=D)))
for D in(sp.Weibull,sp.Gumbel,sp.LogNormal,sp.Exponential,sp.Rayleigh,sp.Uniform,sp.Gompertz,sp.GumbelLEV,sp.Normal,sp.BirnbaumSaunders):
    for how in("MLE","MPS","MSE","MOM","MPP"):
        for t,k in dict(plain={},tr=dict(tr=30.),tl=dict(tl=.05),lfp=dict(lfp=True,c=[0]*25+[1]*5),lfptr=dict(lfp=True,tr=30.),off=dict(offset=True)).items():
            go(f"{D.name} {how} {t}",lambda:P(D.fit(x,how=how,**k)))

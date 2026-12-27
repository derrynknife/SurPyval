import surpyval as sp,numpy as np,warnings,sys; print(sp.__file__)
def go(t,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=f()
        except Exception as e: v=type(e).__name__+": "+str(e)[:170]
    print(t,"|",v,"|",[str(q.message)[:150] for q in w if "Deprec" not in q.category.__name__])
P=lambda m:([float(f"{v:.5g}") for v in m.params],m.optimizer,m.maximum,m.maximum_gap and float(f"{m.maximum_gap:.2g}"),m.maximum_exists,m.maximum_check().status,float(getattr(m,"gamma",0) or 0))
if hasattr(sp.Weibull,"from_moments"):
    go("from_moments",lambda:P(sp.Weibull.from_moments(mean=100,sd=40))); go("gamma",lambda:(lambda m:([float(v) for v in m.params],m.mean(),m.std() if hasattr(m,"std") else m.moment(2)))(sp.Weibull.from_moments(mean=100,sd=40,gamma=20)))
    n=[k for k in dir(sp) if hasattr(getattr(sp,k),"from_moments") and hasattr(getattr(sp,k),"parameter_names")]
    for k in n:
        D=getattr(sp,k)
        for kw in(dict(mean=100.,sd=40.),dict(mean=100.),dict(mean=.4,sd=.1)):
            def f():
                m=D.from_moments(**kw); mu=float(m.mean()); s=float(np.sqrt(max(m.moment(2)-mu**2,0))); return [float(f"{v:.4g}") for v in m.params],"mean",round(mu,5),"sd",round(s,5)
            go(k+str(kw),f)
x=[100,40,150]; c=[0,1,1]
for D in(sp.Weibull,sp.LogNormal,sp.Exponential,sp.Gamma,sp.LogLogistic,sp.Normal,sp.Gumbel):
    for h in("MPS","MSE"): go(f"{D.name} {h} 100 with 40+,150+",lambda:P(D.fit(x,c=c,how=h)))
    go(f"{D.name} MPS 7, found by 12",lambda:P(D.fit([7,12],c=[0,-1],how="MPS")))
for D in(sp.Normal,sp.Weibull,sp.Gumbel,sp.LogNormal): go(f"{D.name} MPP on_d_is_0 one age",lambda:P(D.fit([5,5,5,7],c=[0,0,0,1],how="MPP",on_d_is_0=True))); go("   without",lambda:P(D.fit([5,5,5,7],c=[0,0,0,1],how="MPP")))
r=np.random.default_rng(271226); y=r.weibull(1.5,20)*1000+3000
go("Gompertz thousands MPS",lambda:P(sp.Gompertz.fit(y,how="MPS")))
for D in(sp.Weibull,sp.LogNormal,sp.LogLogistic): go(D.name+" MPS offset",lambda:P(D.fit(y,how="MPS",offset=True))); go(D.name+" MPP offset",lambda:P(D.fit(y,how="MPP",offset=True)))
near=[1e9,1e9+1e-6,1e9+3e-6,1e9+7e-6]
for h in("MPS","MOM"):
    for D in(sp.Weibull,sp.LogLogistic,sp.LogNormal,sp.Normal): go(f"{D.name} {h} near",lambda:P(D.fit(near,how=h))); go("   units",lambda:P(D.fit(np.array([3.,5,8,13])*1e200,how=h)))
Z=r.normal(size=(20,1)); F=y-2900
for f in(sp.WeibullAFT,sp.WeibullPH,sp.LogNormalAFT,sp.AFT(sp.LogLogistic)):
    for h in("MOM","MPS"): go(f"{h}",lambda:(lambda m:([float(v) for v in m.params],m.maximum_check().status,m.param_cb("coef_0",method="bootstrap",n_boot=30,random_state=1).tolist()))(f.fit(F,Z,how=h))); go("  wald",lambda:f.fit(F,Z,how=h).param_cb("coef_0"))
bad=0
for s in range(60):
    q=np.random.default_rng([28,s]); n=10; ZZ=q.normal(size=(n,1)); t=np.exp(q.normal(size=n)); cc=(q.uniform(size=n)<.5)*1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.BuckleyJames.fit(t,ZZ,c=cc)
        except Exception as e: continue
    if not m.converged: bad+=1; print("BJ",s,m.converged,m.maximum_check().status if hasattr(m,"maximum_check") else None,[str(v.message)[:260] for v in w][:1]) if bad<5 else 0
print("BJ not converged",bad)

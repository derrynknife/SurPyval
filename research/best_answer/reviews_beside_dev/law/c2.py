from shift import *
# lr, exact, quantile and mean bounds, draws and pickled names of a changed law against the family's own, shifted
g,inv=F["Weibull"]; a=sp.Weibull.fit(X,c=C); D=shifted("Weibull",g); b=D.fit(X,c=C); 
for n,f in {"qcb lr":lambda m:m.quantile_cb([.1,.5],method="lr"),"qcb wald":lambda m:m.quantile_cb([.1,.5]),"mean lr":lambda m:m.mean_cb(method="lr"),"mean wald":lambda m:m.mean_cb(),"mode":lambda m:m.mode(),"b10":lambda m:m.b_life(10) if hasattr(m,"b_life") else 0,"random":lambda m:np.sort(m.random(20000,seed=1) if 1 else 0)[[2000,10000,18000]],"mrl":lambda m:m.mrl([2.,8.,30.]),"mom3":lambda m:m.moment(3)}.items():
    u,v=val(lambda:f(a)),val(lambda:f(b)); print(n,u,v)
W=sp.Weibull
print("qf arrays",D.qf([.1,.5],np.array([5.,8.]),2.),W.qf([.1,.5],np.array([10.,16.]),2.),"far",D.qf([0,1e-300,1-1e-16,1,1.5,np.nan],5.,.1),W.qf([0,1e-300,1-1e-16,1,1.5,np.nan],10.,.1))
print("mean heavy",D.mean(5.,.2),W.mean(10.,.2),"entropy",D.entropy(5.,2.),W.entropy(10.,2.))
P_=sp.Pareto if hasattr(sp,"Pareto") else None
warnings.simplefilter("always")
with warnings.catch_warnings(record=True) as Q: m=D.fit(X,how="MPP"); print("MPP warns",[str(w.message)[:90] for w in Q])
with warnings.catch_warnings(record=True) as Q: m=D.fit(X); m.plot if 0 else None; print("MLE warns",len(Q))
with warnings.catch_warnings(record=True) as Q: sh=shifted("Weibull",g,cname="Weibull",iname="Weibull"); print(sh.name,[str(w.message) for w in Q])

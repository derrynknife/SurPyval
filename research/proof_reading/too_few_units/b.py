import numpy as np,surpyval as sp,warnings,json; print(sp.__file__)
def go(lab,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=type(e).__name__+": "+str(e)[:230]
    print("--",lab,"\n    ",np.array2string(r,precision=4) if isinstance(r,np.ndarray) else r,[str(z.message)[:140] for z in w if "effective" not in str(z.message)])
r=np.random.default_rng(4); N=400; site=r.integers(0,4,N); Z=np.column_stack([r.normal(size=N),*(np.eye(4)[site][:,1:].T),np.zeros(N)]); Z[0,-1]=1; x=r.weibull(2,N)*10*np.exp(-.3*Z[:,0]); c=(r.random(N)<.3)*1; c[0]=0; w=r.gamma(3,1,N)
for F in("WeibullPH","WeibullAFT","CoxPH"):
    m=getattr(sp,F).fit(x,Z,c=c,w=w); go(F+" se, one site of one unit",m.standard_errors)
    if F!="CoxPH":
        go("   cb elsewhere",lambda:m.cb([5.],Z[1])); go("   summary",lambda:m.summary().to_string())
X,z,w3=[12.,20,33],[0.,1,0],[1.,2,1.5]
for F in("WeibullDistributional","RoystonParmarPH","WeibullAH","NormalPO","WeibullMixtureCure","LogNormalPromotionTimeCure","ExponentialPH","CoxPH"):
    def g(F=F):
        m=getattr(sp,F).fit(X,np.array(z)[:,None],w=w3); return m.standard_errors()
    go(F+" 3 units",g)
m=sp.Weibull.fit([10.,20],w=[1,2]); go("bootstrap",lambda:m.cb([12.],method="bootstrap",n_boot=50,random_state=1)); go("lr",lambda:m.cb([12.],method="lr")); go("lfp",lambda:sp.Weibull.fit([1.,2,3,9],c=[0,0,0,1],n=[1,1,1,9],lfp=True,w=[1,2,1,1]).standard_errors()); go("offset",lambda:sp.Weibull.fit([10.,20,24],w=[1,2,1],offset=True).covariance())
go("hess",lambda:m.hess_inv); go("prob",lambda:sp.Bernoulli.fit([0,1,1],w=[1.,2,1]).covariance()); go("geometric",lambda:sp.Geometric.fit([1,3],w=[1.,2]).covariance())
m=sp.WeibullPH.fit(X,z,w=w3); d=json.loads(json.dumps(m.to_dict())); go("saved regression",lambda:sp.from_dict(d).standard_errors()); go("repr saved",lambda:repr(sp.from_dict(d)))

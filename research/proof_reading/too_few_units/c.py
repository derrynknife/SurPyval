import numpy as np,surpyval as sp,warnings,time; warnings.simplefilter("ignore"); print(sp.__file__)
r=np.random.default_rng(4); N=400; site=r.integers(0,4,N); x=r.weibull(2,N)*10; c=(r.random(N)<.3)*1; c[0]=0; w=r.gamma(3,1,N); g=r.normal(size=N)
one=np.zeros(N); one[0]=1; Z=np.column_stack([g,np.eye(4)[site][:,1:],one]); k=slice(1,None)
for F in("WeibullPH","WeibullAFT","LogNormalAFT","WeibullPO","ExponentialPH"):
    D=getattr(sp,F); a=D.fit(x,Z,c=c,w=w).standard_errors(); b=D.fit(x[k],Z[k,:-1],c=c[k],w=w[k]).standard_errors(); print(F,"all but the one:",np.max(np.abs(a[:-1]/b-1)).round(7),"its own:",a[-1].round(3))
    try: q=D.fit(x,Z,c=c).standard_errors(); print("    without weights, its own:",q[-1].round(3))
    except Exception as e: print(e)
# a reference group of one unit
s2=r.integers(1,4,N); s2[0]=0; Z2=np.eye(4)[s2][:,1:]
print("reference of one:",sp.WeibullPH.fit(x,Z2,c=c,w=w).standard_errors().round(3))
# other regressions, as many units as parameters
def go(l,f):
    try: print(l,np.round(f(),4))
    except Exception as e: print(l,type(e).__name__,str(e)[:150])
X=[12.,20,33,18];z=np.array([[0.],[1],[0],[1]]);W=[1.,2,1.5,1]
go("Distributional",lambda:sp.WeibullDistributional.fit(X,z,w=W).standard_errors()); go("Distributional 4 par",lambda:sp.NormalDistributional.fit(X,z,w=W).standard_errors())
go("RP",lambda:sp.RoystonParmarPH.fit([12.,20,33,41],z[:,0:1],w=W,df=1).standard_errors()); go("RP 3 units",lambda:sp.RoystonParmarPH.fit(X[:3],z[:3],w=W[:3],df=1).standard_errors())
go("AH",lambda:sp.ExponentialAH.fit(X[:2],z[:2],w=W[:2]).standard_errors()); go("PH free fixed",lambda:sp.WeibullPH.fit(X[:3],z[:3],w=W[:3],fixed={"beta":2.}).standard_errors())
go("Aalen",lambda:sp.AalenAdditive.fit(X,z,w=W).cumulative_coefs); 
n=100000; x=r.weibull(2,n)*10; w=r.gamma(3,1,n)
for l,f in(("Weibull",lambda:sp.Weibull.fit(x,w=w)),("PH",lambda:sp.WeibullPH.fit(x,r.normal(size=(n,3)),w=w).covariance())):
    ts=[]
    for _ in range(3): t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    print(l,round(min(ts),2),"s")

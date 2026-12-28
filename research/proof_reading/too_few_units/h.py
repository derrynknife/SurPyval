import numpy as np,surpyval as sp,warnings,time; warnings.simplefilter("ignore"); print(sp.__file__)
r=np.random.default_rng(4); N=200; x=r.weibull(2,N)*10; c=(r.random(N)<.3)*1; w=r.gamma(3,1,N); g=r.normal(size=N); s=r.integers(0,3,N); c[:2]=0
Z=np.column_stack([g,np.eye(3)[s][:,1:],np.zeros(N)]); Z[0,1:]=[0,0,1]; A=[[.3,1,0,0]]; B=[[.3,0,0,1.]]
def go(l,f):
    try: print("  ",l,f())
    except Exception as e: print("  ",l,type(e).__name__,str(e)[:140])
m=sp.WeibullAH.fit(x,Z,c=c,w=w); print("AH",m.params.round(4),m.standard_errors().round(4),m._untold is not None,m.maximum)
for l,f in(("quantile",lambda:m.quantile_cb(.4,B)),("cs",lambda:m.cs_cb([5.],[3.],B)),("sf",lambda:m.cb([5.],B)),("Hf",lambda:m.cb([5.],B,on="Hf"))): go(l,f)
p=sp.WeibullPromotionTimeCure
y=np.where(r.random(N)<.35,60.,np.minimum(x,60)); cc=np.where(y==60,1,c); y[:2]=x[:2]; cc[:2]=0; m=p.fit(y,Z,c=cc,w=w); go("PT mean",lambda:m.mean_cb(B)); go("PT sf",lambda:m.cb([5.],B))
m=sp.WeibullPH.fit(x,Z,c=c,w=w); go("rmst_diff that",lambda:m.rmst_diff(8.,B,A)); go("rmst_diff others",lambda:m.rmst_diff(8.,[[.1,1,0,0]],A))
sm=m.summary(); print(sm.iloc[-1].round(3).tolist()); print([q for q in repr(m).split("\n") if "coef_3" in q or "few" in q])
import surpyval.univariate.adjusted as ad
for nm in("adjusted_curves","AdjustedCurves","adjusted","direct_adjustment","adjust"):
    if hasattr(sp,nm): print(nm, "public")
lev=np.where(Z[:,1]==1,"b",np.where(Z[:,2]==1,"c",np.where(Z[:,3]==1,"d","a")))
def adj():
    import pandas as pd
    df=pd.DataFrame(dict(x=x,c=c,w=w,g=g,arm=(r.random(N)<.5)*1.,one=Z[:,3])); M=sp.WeibullPH.fit(x,df[["arm","one"]].to_numpy(),c=c,w=w); print("   se",M.standard_errors().round(3)); a=sp.direct_adjustment(M,0,[0.,1.]) ; return a.cb([5.],0.)
go("adjusted, over all units",adj)
go("life/activation",lambda:(lambda M:(M.standard_errors(),M.param_cb(M.parameter_names[-1])))(sp.AcceleratedLife(sp.Weibull,sp.InversePower).fit(x,np.where(np.arange(N)==0,3.,1.)[:,None],c=c,w=w)))
# far weights
for e in(1e12,1e6,1e-6,1e-12):
    ww=w.copy(); ww[5]=e; M=sp.WeibullPH.fit(x,Z,c=c,w=ww); print("weight",e,M.standard_errors().round(4))
    ww=w.copy(); ww[0]=e; M=sp.WeibullPH.fit(x,Z,c=c,w=ww); print("  of the lone unit",e,M.standard_errors().round(4),M.params.round(3))
n=100000; xx=r.weibull(2,n)*10; zz=r.normal(size=(n,3)); zz[:,2]=0; zz[0,2]=1; M=sp.WeibullPH.fit(xx,zz,w=r.gamma(3,1,n)); t=time.perf_counter(); M.covariance(); print("time 1e5",round(time.perf_counter()-t,2)); t=time.perf_counter(); M.cb([5.],zz[1:2]); print(round(time.perf_counter()-t,3))
import pickle,copy; k=pickle.loads(pickle.dumps(m)); print("pickled",k.standard_errors().round(3),k.cb([5.],B)); k=copy.deepcopy(m); print("copied",k.cb([5.],B),type(m.covariance()))

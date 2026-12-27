import numpy as np,pandas as pd,surpyval as sp,warnings,json,pickle,copy; 
r=np.random.default_rng([9961,1]); n=24; Z=r.normal(size=(n,2)); x=np.exp(1+Z@[.4,-.3]+.5*r.normal(size=n)); A=sp.AFT
LN,LL=A(sp.LogNormal),A(sp.LogLogistic); i=np.arange(n)
def t(nm,f,cut=230):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f(); o=("OK",np.round(np.ravel(getattr(m,"params",m)),4).tolist() if not isinstance(m,(str,dict)) else str(m)[:cut])
        except Exception as e: o=(type(e).__name__,str(e)[:cut])
    print(nm,"->",*o,"| warns:",[str(q.message)[:120] for q in w][:2])
print("== data"); D=r.normal(size=(n,1))
for nm,L in (("LN",LN),("LL",LL)):
    for how in ("MOM","MPS"):
        K=dict(how=how); print("--",nm,how)
        t("weights",lambda:L.fit(x,Z,w=np.linspace(1,2,n),**K)); t("weights of 1",lambda:L.fit(x,Z,w=np.ones(n),**K),120)
        t("running",lambda:L.fit(x,Z,c=(i%5==0)*1,**K)); t("found",lambda:L.fit(x,Z,c=-(i%5==0)*1,**K),100)
        t("intervals",lambda:L.fit(np.c_[x*.9,x*1.1],Z,**K)); t("zero-width intervals",lambda:L.fit(np.c_[x,x],Z,**K),120)
        t("tl",lambda:L.fit(x,Z,tl=x*.1,**K)); t("tl 0",lambda:L.fit(x,Z,tl=0,**K),90); t("tr",lambda:L.fit(x,Z,tr=1e3,**K),120)
        t("fixed",lambda:L.fit(x,Z,fixed={"coef_0":0.},**K)); t("init",lambda:L.fit(x,Z,init=[1,1,0,0],**K))
        t("penalizer",lambda:L.fit(x,Z,penalizer=.1,**K)); t("repeats",lambda:L.fit(x,np.c_[Z,Z[:,0]*2+1],**K)); t("constant column",lambda:L.fit(x,np.c_[Z,np.ones(n)],**K))
        t("too few",lambda:L.fit(x[:3],Z[:3],**K)); t("fewer than coefs",lambda:L.fit(x[:2],Z[:2],**K)); t("one unit",lambda:L.fit(x[:1],Z[:1],**K)); t("n+1 more",lambda:L.fit(x[:4],Z[:4],**K),90)
        t("age 0",lambda:L.fit(np.r_[0,x[1:]],Z,**K)); t("nan Z",lambda:L.fit(x,np.where((i==3)[:,None],np.nan,Z),**K)); t("nan x",lambda:L.fit(np.r_[np.nan,x[1:]],Z,**K),120); t("inf x",lambda:L.fit(np.r_[np.inf,x[1:]],Z,**K),120)
        t("all one age",lambda:L.fit(np.full(n,3.),Z,**K)); t("explained but one",lambda:L.fit(np.r_[7.,np.exp(Z[1:]@[.4,-.3])],Z,**K),90); t("n counts 0",lambda:L.fit(x,Z,n=i%2,**K),120); t("counts 1e9",lambda:L.fit(x,Z,n=np.where(i==0,10**9,1),**K),90)
        t("huge spread Z",lambda:L.fit(x,Z*[1e-150,1e150],**K),90); t("ages 1e+-300",lambda:L.fit(x*10.**np.where(i%2,299,-299),Z,**K),140); t("near repeat 1e-12",lambda:L.fit(x,np.c_[Z,Z[:,0]+1e-12*D[:,0]],**K),140); t("Z 1-d",lambda:L.fit(x,Z[:,0],**K),90); t("Z empty",lambda:L.fit(x,np.empty((n,0)),**K),140)
print("== other fitters")
df=pd.DataFrame(dict(x=x,a=Z[:,0],b=Z[:,1],g=np.where(i%3==0,"u","v"),c=(i%4==0)*1))
for nm,F in (("ExponentialAFT",sp.ExponentialAFT),("PH LogNormal",sp.PH(sp.LogNormal)),("PO LL",sp.PO(sp.LogLogistic)),("AH W",sp.AH(sp.Weibull)),("Cox",sp.CoxPH),("AFT Gamma",A(sp.Gamma)),("Distributional",sp.Distributional(sp.LogNormal)),("Frailty",sp.Frailty(sp.Weibull)),("AL",getattr(sp,"WeibullInversePower",None))):
    if F is None: continue
    t(nm,lambda:F.fit(x,Z,how="MOM")); 
    if hasattr(F,"fit_from_df"): t(nm+" df",lambda:F.fit_from_df(df,x_col="x",Z_cols=["a","b"],how="MOM"))
class Mine(type(sp.LogNormal)): pass
class Ch(type(sp.LogNormal)):
    def Hf(s,x,*p): return sp.LogNormal.Hf(x,*p)*1.5
t("own same",lambda:A(Mine("Mine")).fit(x,Z,how="MOM")); t("own changed",lambda:A(Ch("Ch")).fit(x,Z,how="MOM"))
for h in ("mom","MSE",None,"MPP"): t("how "+str(h),lambda:LN.fit(x,Z,how=h))
import inspect; sig=inspect.signature(LN.fit_from_df); print(sig)
t("df formula",lambda:LN.fit_from_df(df,x_col="x",formula="a + g",how="MPS")); t("df censor",lambda:LN.fit_from_df(df,x_col="x",c_col="c",Z_cols=["a"],how="MPS"))
for f in ("fit_tvc","fit_tvc_from_df","fit_counting"): print(f,hasattr(LN,f), "how" in str(inspect.signature(getattr(LN,f))) if hasattr(LN,f) else "")
print("LN MOM is MLE:",LN.fit(x,Z,how="MOM").params-LN.fit(x,Z).params)

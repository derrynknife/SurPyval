"""The changelog's sentences, tried one by one (dev and the merged tree)."""
import warnings,numpy as np,surpyval as sp,sys
from surpyval.univariate.regression.accelerated_life import AcceleratedLife,Linear,GeneralLinear
def go(t,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f()
        except Exception as e: print(t,"|",type(e).__name__,str(e)[:130]); return None
    s=[str(v.message)[:110] for v in w]; q=None
    if hasattr(m,"maximum_check"):
        k=m.maximum_check(); q=(m.maximum_exists,k.status,k.gap)
    print(t,"|",m.maximum,getattr(m,"maximum_gap",None),q,np.ravel(m.params).round(4)[:5],s); return m
r=np.random.default_rng(6); n=30; Z=(np.arange(n)%2)[:,None]*1.; x=(5*r.weibull(1.5,n)+.05).round(2); c=(r.random(n)<.2).astype(int); T=sp.RateTable([.01,.03],ages=[0,70]); a=r.integers(40,80,n)*1.
E=lambda **k: sp.ExcessHazard.fit(k.pop("x",x),k.pop("Z",Z),c=k.pop("c",c),rate_table=T,age=a,**k)
go("excess: no events",lambda:E(c=np.ones(n,int))); go("excess: no events in one interval",lambda:E(breaks=[1e-3,3.])); go("excess: an interval nobody watched",lambda:E(breaks=[3.,99.]))
go("excess: separated",lambda:E(Z=(c==0)[:,None]*1.)); go("excess: groups, one interval",lambda:E())
RA=sp.AH(sp.Rayleigh)
go("Rayleigh AH, all found failed late",lambda:RA.fit([5.,6,7,8],Z=[[1.],[0],[1],[0]],c=[-1]*4)); go("Rayleigh AH, running at 0",lambda:RA.fit([0.,0,0,0],Z=[[1.],[0],[1],[0]],c=[1]*4)); go("Rayleigh AH, both",lambda:RA.fit([0.1,.2,7,8],Z=[[1.],[0],[1],[0]],c=[1,1,-1,-1]))
O=[0,1]; X=[0,1,2,3,5,5,4,8]; ZZ=[[1,1],O,O,O,O,[0,2],O,[1,0]]
for F in ("NormalAH","GumbelAH","LogisticAH"):
    go(F+" found failed at 0",lambda:getattr(sp,F).fit([0,1,2,3,5,5,4],Z=[[1.],[1],[2],[1],[1],[2],[1]],c=[-1,0,0,0,0,0,1])); go(F+" running at 0",lambda:getattr(sp,F).fit(X,Z=ZZ,c=[1,0,0,0,0,0,1,1]))
i=np.argmax(x); Zb=Z.copy(); Zb[i]=0
for t,F in (("Weibull",sp.WeibullAH),("Gompertz",sp.AH(sp.Gompertz))): go(t+"AH last balanced",lambda:F.fit(x,Zb,c=c)); go(t+"AH, coefficient held at 0",lambda:F.fit(x,Zb,c=c,fixed={"coef_0":0.})); go(t+"AH, held at .1",lambda:F.fit(x,Zb,c=c,fixed={"coef_0":.1})); go(t+"AH, centred",lambda:F.fit(x,Zb,c=c,center=True))
OWN=sp.CustomDistribution("Weibull",lambda x,a,b:(x/a)**b,["alpha","beta"],((0,None),(0,None)),(0,np.inf))
go("own AH",lambda:sp.AH(OWN).fit(x,Zb,c=c)); go("own Distributional",lambda:sp.Distributional(OWN).fit(x,Z,c=c))
D=sp.WeibullDistributional; go("Distributional held",lambda:D.fit(x,Z,c=c,fixed={"beta":1.2})); go("Distributional held 0",lambda:D.fit(x,Z,c=c,fixed={"beta_coef_0":0.})); 
for k in ("penalty","l2","ridge"): 
    pass
go("Distributional groups",lambda:D.fit(x,Z,c=c)); y=x.copy(); y[Z[:,0]==1]=3.; go("Distributional, one group at one age",lambda:D.fit(y,Z,c=np.zeros(n,int)))
S=r.integers(1,5,n)[:,None]*1.
for d in ("Weibull","Exponential","LogNormal","Normal","Logistic","Gumbel","Gamma"): go(d+" Linear",lambda:AcceleratedLife(getattr(sp,d),Linear).fit(x,S,c=c))
go("Weibull GeneralLinear",lambda:AcceleratedLife(sp.Weibull,GeneralLinear).fit(x,S,c=c))

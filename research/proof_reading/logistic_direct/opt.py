import numpy as np,surpyval as sp,warnings,time,pickle,sys,json; warnings.simplefilter("ignore"); print(sp.__file__)
r=np.random.default_rng(3); I=np.inf; N=60; Z=np.column_stack([r.normal(size=N),(r.random(N)<.5)*1.]); x=np.exp(2+.4*np.log(1/r.random(N)-1)-.3*Z[:,0]); c=(r.random(N)<.3)*1
LLPO=sp.PO(sp.LogLogistic); LLA=sp.AFT(sp.LogLogistic); res={}
def go(l,F,**k):
    kk=dict(c=c); kk.update(k); ZZ=kk.pop("Z",Z); xx=kk.pop("x",x)
    try:
        t=time.perf_counter(); m=F.fit(xx,ZZ,**kk); t=time.perf_counter()-t; s=(str(m.optimizer),str(m.maximum),np.round(m.params,6).tolist(),round(float(m.neg_ll()),7)); 
        try: b=[m.cb([5.],ZZ[:1]).round(6).tolist(),m.quantile_cb(.3,ZZ[:1]).round(5).tolist(),np.round(m.robust_standard_errors(),6).tolist()]
        except Exception as e: b=str(e)[:60]
        try: ch=(m.maximum_check().status,m.maximum_check().theorem)
        except Exception as e: ch=str(e)[:40]
    except Exception as e: s=type(e).__name__+str(e)[:90]; b=ch="";t=0
    print(f"{l:24s}",s,ch,b,round(1e3*t,1))
for n,F in(("PO LL",LLPO),("PO L",sp.LogisticPO),("AFT LL",LLA)):
    go(n,F); go(n+" tl",F,tl=.5); go(n+" tr",F,x=x[c==0],Z=Z[c==0],c=None,tr=1e3); go(n+" fixed",F,fixed={"coef_0":.2}); go(n+" weights",F,w=r.gamma(2,1,N)); go(n+" center",F,center=True); go(n+" init",F,init=[5.,1.,0.,0.])
go("LogisticAFT",sp.LogisticAFT); go("LogLogisticAH",sp.LogLogisticAH) if hasattr(sp,"LogLogisticAH") else None; go("PO Weibull",sp.WeibullPO)
class Mine(type(sp.LogLogistic)):
    def log_sf(self,x,*p): return 1.5*super().log_sf(x,*p)
    def sf(self,x,*p): return super().sf(x,*p)**1.5
    def Hf(self,x,*p): return 1.5*super().Hf(x,*p)
    def hf(self,x,*p): return 1.5*super().hf(x,*p)
    def log_df(self,x,*p): return np.log(1.5)+super().log_df(x,*p)+.5*super().log_sf(x,*p)
go("a user's law",sp.PO(Mine("Mine"))); 
class Same(type(sp.LogLogistic)): pass
go("a user's, no change",sp.PO(Same("Same")))
d={}
for F in("WeibullPH","WeibullAFT"):
    for i in range(60):
        q=np.random.default_rng(i); n=40; z=q.normal(size=(n,2)); y=q.weibull(2,n)*9*np.exp(-.3*z[:,0])+.01; cc=q.choice([0,0,1,2,-1],n); hi=np.where(cc==2,y*1.3,y); m=getattr(sp,F).fit(np.column_stack([y,hi]),z,c=cc); d[F,i]=(m.params,m.neg_ll(),m.covariance())
f=sys.argv[1]
if "x0" in sp.__file__: pickle.dump(d,open(f,"wb"))
else:
    o=pickle.load(open(f,"rb")); print("Weibull: same parameters to the bit",sum(np.array_equal(o[k][0],d[k][0]) for k in d),"of",len(d),"covariance rel",max(np.max(np.abs(o[k][2]/d[k][2]-1)) for k in d))
y=np.array([0.,3,4,6,7,9]); hi=np.array([4.,3,4,6,7,9]); m=sp.WeibullPH.fit(np.column_stack([y,hi]),[[0.],[1],[0],[1],[0],[1]],c=[2,0,0,0,0,1]); print("a range from 0, Weibull",m.optimizer,m.params,m.neg_ll(),m.maximum)
for n,k in((100000,5),(3000,60)):
    z=r.normal(size=(n,k)); y=np.exp(2+.4*np.log(1/r.random(n)-1)-.1*z[:,0]); cc=(r.random(n)<.3)*1; t=time.perf_counter(); m=LLPO.fit(y,z,c=cc); print("time",n,k,m.optimizer,m.maximum,round(time.perf_counter()-t,2))

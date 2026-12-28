import numpy as np,time,surpyval as sp,warnings,sys; warnings.simplefilter("ignore"); print(sp.__file__)
r=np.random.default_rng(3); I=np.inf
def go(lab,F,x,**kw):
    t=time.perf_counter()
    try: m=F.fit(x,**kw); s=(m.optimizer,m.maximum,[float("%.8g"%p) for p in m.params], m.maximum_check().theorem if len(x)<2000 else "")
    except Exception as e: s=type(e).__name__,str(e)[:90]
    print(f"{lab:30s}{1e3*(time.perf_counter()-t):8.1f} ms",*s)
for m in(100,10000,100000):
    x=5+2*r.normal(size=m); c=(r.random(m)<.4)*1; tl=np.where(r.random(m)<.5,x-r.exponential(1.5,m),-I); go(f"{m}",sp.Normal,x,c=c,tl=tl)
x=np.array([4.,6,7,9,11]); c=[0,0,1,0,1]
for tl in(-1e300,-1e308,-1.7e308,-1e155,-1e10,-60): go(f"tl {tl}",sp.Normal,x,c=c,tl=tl)
for tl in(1e-300,5e-324,1e-10): go(f"LogN tl {tl}",sp.LogNormal,x,c=c,tl=tl)
go("none",sp.Normal,x,c=c); go("none LogN",sp.LogNormal,x,c=c)
go("zeros, late, running",sp.LogNormal,[0,0,4,6,7,9,11],c=[0,0,0,0,1,0,1],tl=[-I,-I,1,1,1,-I,-I],zi=True)
go("lfp",sp.LogNormal,x,c=c,tl=1,lfp=True); go("offset",sp.LogNormal,x,c=c,tl=1,offset=True); go("fixed",sp.Normal,x,c=c,tl=1,fixed={"sigma":2.}); go("weights",sp.Normal,x,c=c,tl=1,w=[1,2,1,1,1.]); go("alike",sp.Normal,x,c=c,tl=1,w=[3.]*5)
go("running at entry",sp.Normal,[4,6,7,9,11],c=[0,0,1,0,1],tl=[1,1,7,1,1]); go("running before",sp.Normal,[4,6,7,9,11],c=[0,0,1,0,1],tl=[1,1,8,1,1]); go("failure at entry",sp.Normal,x,c=c,tl=[4,1,1,1,1]); go("all running",sp.Normal,x,c=[1]*5,tl=1)
class U(type(sp.Normal)):
    def log_sf(self,x,*p): return super().log_sf(x,*p)*2
    def sf(self,x,*p): return super().sf(x,*p)**2
go("a user's class",U("U"),x,c=c,tl=1)
if len(sys.argv)<2:
    m=sp.Normal.fit(np.r_[x,x+1],c=c*2,tl=1); print("bootstrap",m.cb([6.,8.],method="bootstrap",n_boot=200,random_state=1).round(5).tolist())
    print("start of others",sp.InverseGaussian.fit(x,c=c,tl=1).params, sp.LogNormalAFT.fit(x,[[0],[1],[0],[1],[0]],c=c,tl=1).params, sp.NormalAFT.fit(np.r_[x,x+1.5],np.arange(10.)[:,None]%3,c=c*2,tl=1).params)

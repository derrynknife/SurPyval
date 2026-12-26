"""Data with no best fit (every failure at the end of the watch, or unbalanced), a user's class, and larger samples."""
import sys,json,time,copy,warnings,numpy as np,surpyval as sp,autograd.numpy as anp
out=[]; FIT={"W":sp.WeibullAH,"G":sp.AH(sp.Gompertz)}
class Mine(type(sp.WeibullAH)):
    "a hazard of the user's: a multiplier, not a sum"
    def Hf(self,x,Z,*p): return sp.Weibull.Hf(x,*p[:2])*anp.exp(anp.dot(Z,anp.array(p[2:])))
    def hf(self,x,Z,*p): return sp.Weibull.hf(x,*p[:2])*anp.exp(anp.dot(Z,anp.array(p[2:])))
    def log_hf(self,x,Z,*p): return anp.log(self.hf(x,Z,*p))
    def sf(self,x,Z,*p): return anp.exp(-self.Hf(x,Z,*p))
    def log_sf(self,x,Z,*p): return -self.Hf(x,Z,*p)
    def df(self,x,Z,*p): return self.hf(x,Z,*p)*self.sf(x,Z,*p)
    def log_df(self,x,Z,*p): return self.log_hf(x,Z,*p)-self.Hf(x,Z,*p)
f=copy.copy(sp.WeibullAH); f.__class__=Mine; FIT["U"]=f
def one(tag,k,**a):
    t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=FIT[k].fit(**a); r=[m.maximum,float(m.neg_ll()),[float(v) for v in m.params]]
        except Exception as ex: r=[type(ex).__name__,None,str(ex)[:120]]
    out.append([k,*tag,*r,sorted(str(v.message)[:110] for v in w),time.time()-t])
for i in range(15):
    r=np.random.default_rng([20461230,i]); n=int(r.integers(8,20)); x=np.round(6*r.weibull(1.5,n)+.05,3); e=np.round(x*r.uniform(0,.8,n)*(r.random(n)<.7),3); Z=np.round(r.normal(size=(n,1)),2); c=(r.random(n)<.3).astype(int); c[0]=0
    tl=lambda e:np.where(e>0,e,-np.inf)
    y=x.copy(); d=c.copy(); y[c==0]=x.max(); 
    for k in "WG": one((i,"end"),k,x=y,Z=Z,c=d,tl=tl(np.minimum(e,.9*y)))
    y=x.copy(); d[:]=1; d[np.argmax(x)]=0
    for k in "WG": one((i,"last"),k,x=y,Z=Z,c=d,tl=tl(e))
    for k in "WG": one((i,"signs"),k,x=x,Z=np.abs(Z)+.1,c=c,tl=tl(e))
    one((i,"user"),"U",x=x,Z=Z,c=c,tl=tl(e))
for n,p in ((200,1),(200,3),(2000,2),(8000,2)):
    r=np.random.default_rng([20461230,99,n,p]); x=6*r.weibull(1.5,n)+.05; e=x*r.uniform(0,.8,n)*(r.random(n)<.7); Z=r.random((n,p)); c=(r.random(n)<.3).astype(int)
    for k in "WG": one((n,f"size p={p}"),k,x=x,Z=Z,c=c,tl=np.where(e>0,e,-np.inf))
json.dump(out,open(sys.argv[1],"w"))

"""Oracle: a user's subclass whose law is the family's at shifted parameters. Every answer must be the family's own, with the shift."""
import warnings,sys,numpy as np,autograd.numpy as anp,inspect,json
import surpyval as sp
warnings.simplefilter("ignore"); np.seterr(all="ignore")
LAWF=["hf","Hf","sf","ff","df","log_hf","log_sf","log_ff","log_df"]
def shifted(name,g,only=LAWF,cname="Mine",iname=None,how="class"):
    fam=getattr(sp,name); base=type(fam)
    def mk(n):
        f=getattr(fam,n)
        return lambda self,x,*p,**k: f(x,*g(*p),**k)
    d={n:mk(n) for n in only if hasattr(fam,n)}
    if how=="mixin": M=type("Mix",(),d); C=type(cname,(M,base),{})
    elif how=="sub": A=type("A",(base,),d); C=type(cname,(A,),{"note":1})
    else: C=type(cname,(base,),d)
    C.__module__="users"; globals()[cname]=C
    try: return C(iname or cname)
    except TypeError:
        o=C.__new__(C); o.__dict__.update(fam.__dict__); return o
def same(name,cname="Same",iname=None):
    fam=getattr(sp,name); C=type(cname,(type(fam),),{"note":lambda self:1}); C.__module__="users"
    try: return C(iname or cname)
    except TypeError: o=C.__new__(C); o.__dict__.update(fam.__dict__); return o
F={"Exponential":(lambda r:(r+.02,),lambda p:np.array([p[0]-.02])),"Normal":(lambda m,s:(m+3.,s),lambda p:np.array([p[0]-3,p[1]])),"LogNormal":(lambda m,s:(m+.5,s),lambda p:np.array([p[0]-.5,p[1]])),
   "InverseGaussian":(lambda m,l:(m*2,l),lambda p:np.array([p[0]/2,p[1]])),"Weibull":(lambda a,b:(a*2,b),lambda p:np.array([p[0]/2,p[1]])),"Gamma":(lambda a,b:(a,b*2),lambda p:np.array([p[0],p[1]/2])),"Rayleigh":(lambda s:(s*2,),lambda p:np.array([p[0]/2])),"Gumbel":(lambda m,s:(m+3.,s),lambda p:np.array([p[0]-3,p[1]])),"Logistic":(lambda m,s:(m+3.,s),lambda p:np.array([p[0]-3,p[1]])),"LogLogistic":(lambda a,b:(a*2,b),lambda p:np.array([p[0]/2,p[1]])),"Uniform":(lambda a,b:(a+1.,b+1.),lambda p:p-1.)}
r=np.random.default_rng(3601); X=np.round(r.weibull(1.8,24)*10+2,2); C=(np.arange(24)%5==0).astype(int); Z=r.normal(size=(24,1)); E=np.where(C==1,None,np.where(np.arange(24)%2,"a","b")).astype(object)
def val(f):
    try:
        v=f(); return v if isinstance(v,str) else np.round(np.ravel(np.asarray(v,float)),5)
    except Exception as e: return "!"+type(e).__name__+" "+str(e)[:90]
